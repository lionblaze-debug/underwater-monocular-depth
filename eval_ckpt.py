from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from dataset_depth import load_rgb_tiff, load_depth_tiff
from model_depth import build_depth_model, get_final_depth


class EvalDataset(Dataset):
    def __init__(self, pairs, crop_size, depth_min, depth_max):
        self.pairs = pairs
        self.crop_h, self.crop_w = crop_size
        self.depth_min, self.depth_max = depth_min, depth_max

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        import torch.nn.functional as F
        img_path, depth_path = self.pairs[idx]
        rgb = load_rgb_tiff(img_path)
        depth = load_depth_tiff(depth_path)
        if rgb.shape[-2:] != depth.shape[-2:]:
            depth = F.interpolate(depth.unsqueeze(0), size=rgb.shape[-2:],
                                  mode="nearest").squeeze(0)
        H, W = rgb.shape[-2:]
        ch, cw = min(self.crop_h, H), min(self.crop_w, W)
        top, left = (H - ch) // 2, (W - cw) // 2
        rgb = rgb[:, top:top + ch, left:left + cw]
        depth = depth[:, top:top + ch, left:left + cw]
        valid = ((depth > self.depth_min) & (depth < self.depth_max)).float()
        depth = depth.clamp(self.depth_min, self.depth_max) * valid
        return rgb, depth, valid, img_path.stem


def load_scene_pairs(root, scene):
    img_dir = root / scene / "imgs" / "LFT"
    depth_dir = root / scene / "depth" / "LFT"
    depth_files = {p.stem: p for p in sorted(depth_dir.glob("*.tif"))}
    pairs = []
    for img_path in sorted(img_dir.glob("*.tif")):
        stem = f"{img_path.stem}_abs_depth"
        if stem in depth_files:
            pairs.append((img_path, depth_files[stem]))
    return sorted(pairs, key=lambda x: x[0].stem)


def split_pairs(pairs, mode, val_ratio=0.2, val_stride=5, block_size=30, seed=42):
    n = len(pairs)
    if mode == "tail":
        n_val = max(1, int(n * val_ratio))
        return pairs[-n_val:]
    if mode == "uniform":
        return [pairs[i] for i in range(0, n, val_stride)]
    if mode == "block":
        rng = random.Random(seed)
        n_blocks = (n + block_size - 1) // block_size
        val_blocks = set(rng.sample(range(n_blocks), max(1, int(n_blocks * val_ratio))))
        return [p for i, p in enumerate(pairs) if i // block_size in val_blocks]
    raise ValueError(mode)


@torch.no_grad()
def evaluate(model, loader, device, depth_min, depth_max):
    sums = dict(abs_rel=0.0, sq_rel=0.0, rmse=0.0, rmse_log=0.0,
                d1=0.0, d2=0.0, d3=0.0)
    n = 0
    for rgb, gt, valid, _ in loader:
        rgb = rgb.to(device)
        gt = gt.to(device)
        valid = valid.to(device)
        pred = get_final_depth(model(rgb))
        m = valid.bool()
        if m.sum() < 100:
            continue
        p = pred[m].clamp(min=1e-3)
        g = gt[m].clamp(min=1e-3)
        th = torch.max(p / g, g / p)
        sums["abs_rel"] += ((p - g).abs() / g).mean().item()
        sums["sq_rel"] += (((p - g) ** 2) / g).mean().item()
        sums["rmse"] += torch.sqrt(((p - g) ** 2).mean()).item()
        sums["rmse_log"] += torch.sqrt(((torch.log(p) - torch.log(g)) ** 2).mean()).item()
        sums["d1"] += (th < 1.25).float().mean().item()
        sums["d2"] += (th < 1.25 ** 2).float().mean().item()
        sums["d3"] += (th < 1.25 ** 3).float().mean().item()
        n += 1
    n = max(n, 1)
    return {k: v / n for k, v in sums.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--root", type=str, default="/root/autodl-tmp/FLSea")
    p.add_argument("--scenes", type=str, nargs="+", default=["rock_garden1"])
    p.add_argument("--use", type=str, default="ema", choices=["model", "ema", "swa"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]

    model = build_depth_model(a["backbone"], pretrained=False,
                              d_min=a["depth_min"], d_max=a["depth_max"],
                              norm=a.get("norm", "gn")).to(device)

    if args.use == "swa":
        sd = ck.get("model") if ck.get("epoch") == "swa" else ck.get("swa_model")
        if sd is None:
            sd = ck["model"]  # best.pt 被 SWA 覆盖时用 model
    elif args.use == "ema" and ck.get("ema"):
        sd = ck["ema"]
    else:
        sd = ck["model"]

    model.load_state_dict(sd)
    model.eval()

    print(f"ckpt: {args.ckpt}")
    print(f"use : {args.use}, epoch={ck.get('epoch')}")
    print(f"d=[{a['depth_min']},{a['depth_max']}], norm={a.get('norm')}")
    print(f"scenes={args.scenes}")
    print()

    for mode in ("tail", "uniform", "block"):
        pairs = []
        for scene in args.scenes:
            all_p = load_scene_pairs(Path(args.root), scene)
            pairs.extend(split_pairs(all_p, mode))
        ds = EvalDataset(pairs, tuple(a["crop_size"]), a["depth_min"], a["depth_max"])
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
        m = evaluate(model, loader, device, a["depth_min"], a["depth_max"])
        print(f"[{mode:>7s}] n={len(pairs):4d} | "
              f"AbsRel={m['abs_rel']:.4f}  RMSE={m['rmse']:.4f}  "
              f"δ1={m['d1']:.4f}  δ2={m['d2']:.4f}  δ3={m['d3']:.4f}")


if __name__ == "__main__":
    main()