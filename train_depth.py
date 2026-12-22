from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

from dataset_depth import get_depth_loader
from model_depth import build_depth_model, get_final_depth


# ===========================================================================
# Losses
# ===========================================================================
def silog_loss(pred, gt, valid, lam=0.85):
    m = valid.bool()
    if m.sum() < 100:
        return torch.tensor(0.0, device=pred.device)
    d = torch.log(pred[m].clamp(min=1e-3)) - torch.log(gt[m].clamp(min=1e-3))
    return (d ** 2).mean() - lam * (d.mean() ** 2)


def depth_loss(pred, gt, valid, w_l1=0.1, w_silog=1.0, lam=0.85,
               near_weight=1.0, near_thresh=1.0):
    m = valid.bool()
    if m.sum() < 100:
        return torch.tensor(0.0, device=pred.device)

    if near_weight > 1.0:
        weight = valid.clone()
        near_mask = (gt < near_thresh) & m
        weight = torch.where(near_mask,
                             torch.full_like(weight, near_weight),
                             weight) * valid
        w_sum = weight.sum().clamp_min(1e-6)
        l1 = ((pred - gt).abs() * weight).sum() / w_sum
        d = (torch.log(pred.clamp(min=1e-3)) -
             torch.log(gt.clamp(min=1e-3))) * valid
        w_d = (d * weight).sum() / w_sum
        w_d2 = (d * d * weight).sum() / w_sum
        si = w_d2 - lam * w_d ** 2
    else:
        l1 = (pred[m] - gt[m]).abs().mean()
        si = silog_loss(pred, gt, valid, lam=lam)

    return w_l1 * l1 + w_silog * si


def multi_scale_loss(pred_dict, gt, valid, scale_weights,
                     near_weight=1.0, near_thresh=1.0):
    """
    对 dict 里每个尺度分别算 depth_loss，按 scale_weights 加权求和。
    GT / valid 用 nearest 下采样到每个尺度的 size。
    """
    total = torch.tensor(0.0, device=gt.device)
    for key, w in scale_weights.items():
        if w <= 0 or key not in pred_dict:
            continue
        pred_k = pred_dict[key]
        if pred_k.shape[-2:] != gt.shape[-2:]:
            gt_k = F.interpolate(gt, size=pred_k.shape[-2:], mode="nearest")
            v_k = F.interpolate(valid, size=pred_k.shape[-2:], mode="nearest")
        else:
            gt_k, v_k = gt, valid
        total = total + w * depth_loss(pred_k, gt_k, v_k,
                                       near_weight=near_weight,
                                       near_thresh=near_thresh)
    return total


# ===========================================================================
# Metrics
# ===========================================================================
class DepthMetrics:
    def __init__(self):
        self.reset()

    def reset(self):
        for k in ("abs_rel", "sq_rel", "rmse", "rmse_log", "d1", "d2", "d3"):
            setattr(self, "sum_" + k, 0.0)
        self.n = 0

    @torch.no_grad()
    def update(self, pred, gt, valid):
        m = valid.bool()
        if m.sum() < 100:
            return
        p = pred[m].clamp(min=1e-3)
        g = gt[m].clamp(min=1e-3)
        th = torch.max(p / g, g / p)
        self.sum_abs_rel += ((p - g).abs() / g).mean().item()
        self.sum_sq_rel += (((p - g) ** 2) / g).mean().item()
        self.sum_rmse += torch.sqrt(((p - g) ** 2).mean()).item()
        self.sum_rmse_log += torch.sqrt(
            ((torch.log(p) - torch.log(g)) ** 2).mean()
        ).item()
        self.sum_d1 += (th < 1.25).float().mean().item()
        self.sum_d2 += (th < 1.25 ** 2).float().mean().item()
        self.sum_d3 += (th < 1.25 ** 3).float().mean().item()
        self.n += 1

    def compute(self):
        n = max(self.n, 1)
        return {"abs_rel": self.sum_abs_rel / n, "sq_rel": self.sum_sq_rel / n,
                "rmse": self.sum_rmse / n, "rmse_log": self.sum_rmse_log / n,
                "d1": self.sum_d1 / n, "d2": self.sum_d2 / n, "d3": self.sum_d3 / n,
                "n_frames": self.n}


# ===========================================================================
# EMA / SWA
# ===========================================================================
class ModelEMA:
    def __init__(self, model, decay=0.9999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for e, m in zip(self.ema.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)


class SWA:
    def __init__(self, start_epoch=15, eval_every=2):
        self.start = start_epoch
        self.every = eval_every
        self.n = 0
        self.avg = None

    def maybe_add(self, model, epoch):
        if epoch < self.start or (epoch - self.start) % self.every != 0:
            return
        sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if self.avg is None:
            self.avg = sd
        else:
            for k in self.avg:
                if self.avg[k].dtype.is_floating_point:
                    self.avg[k] = (self.avg[k] * self.n + sd[k]) / (self.n + 1)
                else:
                    self.avg[k] = sd[k]
        self.n += 1

    def get(self):
        return self.avg


# ===========================================================================
# Train / Eval
# ===========================================================================
def train_epoch(model, loader, optimizer, device, args, epoch,
                scaler=None, ema=None):
    model.train()
    frozen_backbone = args.freeze_backbone and (
        args.unfreeze_after < 0 or epoch <= args.unfreeze_after)
    if frozen_backbone:
        model.backbone.eval()

    # output_only 阶段：只训 4 个输出头，其余冻结
    output_only = args.output_only_until > 0 and epoch <= args.output_only_until
    if output_only:
        for name, p in model.head.named_parameters():
            p.requires_grad_("out" in name)
    else:
        for p in model.head.parameters():
            p.requires_grad_(True)

    # output_only 阶段只算 d0（其余尺度特征来自冻结层，加了也无意义）
    if output_only:
        scale_weights = {"d0": 1.0}
    else:
        scale_weights = {"d0": 1.0, "d1": 0.5, "d2": 0.25, "d3": 0.125}

    total, n = 0.0, 0
    for rgb, depth, valid, _ in loader:
        rgb = rgb.to(device, non_blocking=True)
        depth = depth.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                pred_dict = model(rgb)
                loss = multi_scale_loss(
                    pred_dict, depth, valid, scale_weights,
                    near_weight=args.near_weight,
                    near_thresh=args.near_thresh)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred_dict = model(rgb)
            loss = multi_scale_loss(
                pred_dict, depth, valid, scale_weights,
                near_weight=args.near_weight,
                near_thresh=args.near_thresh)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                args.grad_clip)
            optimizer.step()

        if ema is not None:
            ema.update(model)
        total += loss.item() * rgb.size(0)
        n += rgb.size(0)
    return total / max(n, 1)


@torch.no_grad()
def eval_epoch(model, loader, device):
    """评估只取 d0，且 loss 不加权（AbsRel 必须反映真实误差）。"""
    model.eval()
    metrics = DepthMetrics()
    total, n = 0.0, 0
    for rgb, depth, valid, _ in loader:
        rgb = rgb.to(device)
        depth = depth.to(device)
        valid = valid.to(device)
        pred_dict = model(rgb)
        pred = get_final_depth(pred_dict)
        loss = depth_loss(pred, depth, valid)
        metrics.update(pred, depth, valid)
        total += loss.item() * rgb.size(0)
        n += rgb.size(0)
    return total / max(n, 1), metrics.compute()


# ===========================================================================
# Main
# ===========================================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default="/root/autodl-tmp/FLSea")
    p.add_argument("--scenes", type=str, nargs="+", default=["rock_garden1"])
    p.add_argument("--output", type=str, default="/root/autodl-tmp/ckpt_depth")
    p.add_argument("--crop-size", type=int, nargs=2, default=[320, 640])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone-lr-scale", type=float, default=0.1)
    p.add_argument("--last-stage-lr-scale", type=float, default=0.03,
                   help="解冻最后 1 个 stage 时，它的 lr = args.lr * 这个值")
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--backbone", type=str, default="resnet18",
                   choices=["convnext_tiny", "resnet18", "mambaout_t"])
    p.add_argument("--depth-min", type=float, default=0.3)
    p.add_argument("--depth-max", type=float, default=13.0)
    p.add_argument("--norm", type=str, default="gn", choices=["bn", "gn"])

    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--unfreeze-after", type=int, default=-1,
                   help="-1=始终冻结；N=前 N epoch 冻结，N+1 起全部解冻")
    p.add_argument("--unfreeze-last-stage", action="store_true",
                   help="冻结 backbone 但解冻最后 1 个 stage（layer4 / stages.3）")
    p.add_argument("--output-only-until", type=int, default=0)

    p.add_argument("--use-ema", action="store_true")
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--use-swa", action="store_true")
    p.add_argument("--swa-start", type=int, default=30)
    p.add_argument("--swa-every", type=int, default=2)

    p.add_argument("--val-mode", type=str, default="uniform",
                   choices=["tail", "uniform", "block"])
    p.add_argument("--val-stride", type=int, default=5)
    p.add_argument("--block-size", type=int, default=30)
    p.add_argument("--block-seed", type=int, default=42)
    p.add_argument("--scene-balance", action="store_true")

    p.add_argument("--color-norm", action="store_true")
    p.add_argument("--color-norm-target", type=str, default="rock_garden1")

    p.add_argument("--near-weight", type=float, default=1.0)
    p.add_argument("--near-thresh", type=float, default=1.0)

    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    print("=" * 78)
    for k, v in vars(args).items():
        print(f"{k:>20}: {v}")
    print("=" * 78)

    root = Path(args.root)
    _, train_loader = get_depth_loader(
        root, args.scenes, "train",
        crop_size=tuple(args.crop_size), batch_size=args.batch_size,
        workers=args.workers, depth_min=args.depth_min, depth_max=args.depth_max,
        val_mode=args.val_mode, val_stride=args.val_stride,
        block_size=args.block_size, block_seed=args.block_seed,
        scene_balance=args.scene_balance,
        color_norm=args.color_norm,
        color_norm_target=args.color_norm_target)
    _, val_loader = get_depth_loader(
        root, args.scenes, "val",
        crop_size=tuple(args.crop_size), batch_size=args.batch_size,
        workers=args.workers, depth_min=args.depth_min, depth_max=args.depth_max,
        val_mode=args.val_mode, val_stride=args.val_stride,
        block_size=args.block_size, block_seed=args.block_seed,
        scene_balance=False,
        color_norm=args.color_norm,
        color_norm_target=args.color_norm_target)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    model = build_depth_model(
        args.backbone, pretrained=True,
        d_min=args.depth_min, d_max=args.depth_max, norm=args.norm,
    ).to(device)

    # ============ 冻结策略 ============
    if args.freeze_backbone:
        for p_ in model.backbone.parameters():
            p_.requires_grad = False

        if args.unfreeze_last_stage:
            # 只解冻最后 1 个 stage
            n_unfrozen = 0
            for n_, p_ in model.backbone.named_parameters():
                if "layer4" in n_ or "stages.3" in n_:
                    p_.requires_grad = True
                    n_unfrozen += p_.numel()
            print(f"[freeze] backbone frozen EXCEPT last stage "
                  f"({n_unfrozen/1e6:.2f}M params unfrozen)")
        else:
            print("[freeze] backbone fully frozen")

        model.backbone.eval()

    n_params = sum(p_.numel() for p_ in model.parameters()) / 1e6
    n_trainable = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad) / 1e6
    print(f"Params: {n_params:.2f}M (trainable: {n_trainable:.2f}M)")

    # ============ 分层 optimizer ============
    head_params = list(model.head.parameters())
    backbone_high = []  # 最后 stage（解冻时）
    backbone_low = []   # 其他 backbone（默认冻结，unfreeze-after 时激活）
    for n_, p_ in model.backbone.named_parameters():
        if not p_.requires_grad:
            continue
        if "layer4" in n_ or "stages.3" in n_:
            backbone_high.append(p_)
        else:
            backbone_low.append(p_)

    param_groups = [{"params": head_params, "lr": args.lr}]
    if backbone_high:
        param_groups.append({
            "params": backbone_high,
            "lr": args.lr * args.last_stage_lr_scale})
    if backbone_low:
        param_groups.append({
            "params": backbone_low,
            "lr": args.lr * args.backbone_lr_scale})

    for gi, g in enumerate(param_groups):
        print(f"[optim] group {gi}: {len(g['params'])} tensors, lr={g['lr']:.2e}")

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    def lr_lam(ep):
        w = args.warmup_epochs
        if ep < w:
            return (ep + 1) / max(1, w)
        prog = (ep - w) / max(1, args.epochs - w)
        return 0.5 * (1 + math.cos(math.pi * prog))

    scheduler = LambdaLR(optimizer, lr_lam)
    scaler = torch.cuda.amp.GradScaler() if args.amp and device.type == "cuda" else None
    ema = ModelEMA(model, args.ema_decay) if args.use_ema else None
    swa = SWA(args.swa_start, args.swa_every) if args.use_swa else None

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    best_abs_rel = float("inf")
    best_source = "model"

    print("\n=== Training start ===\n")
    for epoch in range(1, args.epochs + 1):
        # unfreeze-after：到点后全部解冻（与 unfreeze-last-stage 互斥）
        if (args.freeze_backbone and args.unfreeze_after > 0
                and not args.unfreeze_last_stage
                and epoch == args.unfreeze_after + 1):
            print(f"[unfreeze] full backbone at epoch {epoch}", flush=True)
            for p_ in model.backbone.parameters():
                p_.requires_grad = True

        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, device, args,
                                 epoch, scaler=scaler, ema=ema)

        eval_model = ema.ema if ema is not None else model
        val_loss, val_m = eval_epoch(eval_model, val_loader, device)
        scheduler.step()

        if swa is not None:
            swa.maybe_add(model, epoch)

        print(
            f"== Epoch {epoch}/{args.epochs} train={train_loss:.4f} val={val_loss:.4f} | "
            f"AbsRel={val_m['abs_rel']:.4f} RMSE={val_m['rmse']:.4f} "
            f"δ1={val_m['d1']:.4f} δ2={val_m['d2']:.4f} δ3={val_m['d3']:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e} "
            f"t={time.time() - t0:.0f}s ==", flush=True)

        state = {"epoch": epoch, "model": model.state_dict(),
                 "ema": ema.ema.state_dict() if ema is not None else None,
                 "optimizer": optimizer.state_dict(),
                 "train_loss": train_loss, "val_loss": val_loss,
                 "val_metrics": val_m, "args": vars(args)}
        torch.save(state, out / "last.pt")
        if val_m["abs_rel"] < best_abs_rel:
            best_abs_rel = val_m["abs_rel"]
            best_source = "ema" if ema is not None else "model"
            torch.save(state, out / "best.pt")
            print(f"  [best] saved (AbsRel={best_abs_rel:.4f} from {best_source})",
                  flush=True)

    # SWA 最终评估
    if swa is not None and swa.get() is not None:
        print("\n=== SWA eval ===")
        m_swa = build_depth_model(
            args.backbone, pretrained=False,
            d_min=args.depth_min, d_max=args.depth_max, norm=args.norm,
        ).to(device)
        m_swa.load_state_dict(swa.get())
        _, metrics_swa = eval_epoch(m_swa, val_loader, device)
        print(f"SWA: AbsRel={metrics_swa['abs_rel']:.4f}  "
              f"δ1={metrics_swa['d1']:.4f}  δ2={metrics_swa['d2']:.4f}")
        torch.save({"model": swa.get(), "val_metrics": metrics_swa,
                    "args": vars(args), "epoch": "swa",
                    "ema": None, "optimizer": None,
                    "train_loss": 0.0, "val_loss": 0.0},
                   out / "swa.pt")
        if metrics_swa["abs_rel"] < best_abs_rel:
            best_abs_rel = metrics_swa["abs_rel"]
            best_source = "swa"
            print(f"  [best] SWA is better, copied to best.pt", flush=True)
            torch.save({"model": swa.get(), "val_metrics": metrics_swa,
                        "args": vars(args), "epoch": "swa",
                        "ema": None, "optimizer": None,
                        "train_loss": 0.0, "val_loss": 0.0},
                       out / "best.pt")

    print(f"\nBest AbsRel: {best_abs_rel:.4f} (from {best_source})")
    print(f"Checkpoint: {out.resolve()}")


if __name__ == "__main__":
    main()