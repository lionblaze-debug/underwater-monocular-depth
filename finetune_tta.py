"""
P6_2 的权重在 g2 上做 TTA 微调。
冻结 backbone + head 的高层（dec3/dec2/dec1），
只训 head 的低层（up0/dec0/out），让模型在 g2 上适配。
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from dataset_depth import FLSeaDepthDataset, get_depth_loader
from model_depth import build_depth_model,get_final_depth
from train_depth import depth_loss, eval_epoch, DepthMetrics


def set_trainable(model, mode):
    """mode: 'out_only' / 'head_low' / 'all_head'"""
    for p in model.parameters():
        p.requires_grad = False

    if mode == "out_only":
        for n, p in model.head.named_parameters():
            if "out" in n:
                p.requires_grad = True
    elif mode == "head_low":
        for n, p in model.head.named_parameters():
            if any(k in n for k in ["out", "dec0", "up0"]):
                p.requires_grad = True
    elif mode == "all_head":
        for p in model.head.parameters():
            p.requires_grad = True
    else:
        raise ValueError(mode)


def train_one(model, loader, optimizer, device, args, scaler=None):
    model.train()
    model.backbone.eval()  # 冻结 backbone 的 BN
    total, n = 0.0, 0
    for rgb, depth, valid, _ in loader:
        rgb = rgb.to(device, non_blocking=True)
        depth = depth.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                pred = get_final_depth(model(rgb))
                loss = depth_loss(pred, depth, valid,
                                  near_weight=args.near_weight)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = get_final_depth(model(rgb))
            loss = depth_loss(pred, depth, valid, near_weight=args.near_weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                args.grad_clip)
            optimizer.step()

        total += loss.item() * rgb.size(0)
        n += rgb.size(0)
    return total / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True,
                   help="P6_2 的 best.pt")
    p.add_argument("--root", type=str, default="/root/autodl-tmp/FLSea")
    p.add_argument("--target-scene", type=str, default="rock_garden2")
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--mode", type=str, default="head_low",
                   choices=["out_only", "head_low", "all_head"])
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--crop-size", type=int, nargs=2, default=[320, 640])
    p.add_argument("--near-weight", type=float, default=2.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--color-norm", action="store_true")
    p.add_argument("--color-norm-target", type=str, default="rock_garden1")
    p.add_argument("--patience", type=int, default=10,
                   help="val 连续 N epoch 不提升则早停")
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    print("=" * 78)
    for k, v in vars(args).items():
        print(f"{k:>20}: {v}")
    print("=" * 78)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    sd = ck["model"] if ck.get("epoch") == "swa" else ck["model"]

    model = build_depth_model(
        a["backbone"], pretrained=False,
        d_min=a["depth_min"], d_max=a["depth_max"],
        norm=a.get("norm", "gn"),
    ).to(device)
    model.load_state_dict(sd)
    print(f"[init] loaded {args.ckpt} (epoch={ck.get('epoch')})")

    set_trainable(model, args.mode)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[trainable] mode={args.mode}, {n_trainable:.2f}M params")

    # 数据：target scene 的 train split
    _, train_loader = get_depth_loader(
        Path(args.root), [args.target_scene], "train",
        crop_size=tuple(args.crop_size), batch_size=args.batch_size,
        workers=args.workers,
        depth_min=a["depth_min"], depth_max=a["depth_max"],
        color_norm=args.color_norm,
        color_norm_target=args.color_norm_target)
    _, val_loader = get_depth_loader(
        Path(args.root), [args.target_scene], "val",
        crop_size=tuple(args.crop_size), batch_size=args.batch_size,
        workers=args.workers,
        depth_min=a["depth_min"], depth_max=a["depth_max"],
        color_norm=args.color_norm,
        color_norm_target=args.color_norm_target)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr,
                                  weight_decay=1e-4)
    scheduler = LambdaLR(optimizer,
                         lambda ep: 0.5 * (1 + math.cos(math.pi * ep / args.epochs)))
    scaler = torch.cuda.amp.GradScaler() if args.amp and device.type == "cuda" else None

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    best_abs_rel = float("inf")
    patience_cnt = 0

    print("\n=== TTA finetune start ===\n")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one(model, train_loader, optimizer, device, args,
                               scaler=scaler)
        val_loss, val_m = eval_epoch(model, val_loader, device)
        scheduler.step()

        print(f"== Epoch {epoch}/{args.epochs} train={train_loss:.4f} "
              f"val={val_loss:.4f} | AbsRel={val_m['abs_rel']:.4f} "
              f"RMSE={val_m['rmse']:.4f} δ1={val_m['d1']:.4f} | "
              f"lr={optimizer.param_groups[0]['lr']:.2e} "
              f"t={time.time() - t0:.0f}s ==", flush=True)

        state = {"epoch": epoch, "model": model.state_dict(),
                 "val_metrics": val_m, "args": vars(args),
                 "init_ckpt": args.ckpt, "mode": args.mode}
        torch.save(state, out / "last.pt")

        if val_m["abs_rel"] < best_abs_rel - 1e-4:
            best_abs_rel = val_m["abs_rel"]
            patience_cnt = 0
            torch.save(state, out / "best.pt")
            print(f"  [best] saved (AbsRel={best_abs_rel:.4f})", flush=True)
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"[early stop] no improvement for {args.patience} epochs",
                      flush=True)
                break

    print(f"\nBest AbsRel: {best_abs_rel:.4f}")
    print(f"Checkpoint: {out.resolve()}")


if __name__ == "__main__":
    main()