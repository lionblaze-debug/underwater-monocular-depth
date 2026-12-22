import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset_depth import get_depth_loader
from model_depth import build_depth_model, get_final_depth

def build_buckets(d_max):
    """根据 d_max 动态生成桶边界，覆盖近/中/远所有区间。"""
    if d_max <= 5.0:
        base = [0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    elif d_max <= 10.0:
        base = [0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    else:  # 覆盖 canyon 的 12m+
        base = [0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0]
    edges = [e for e in base if e <= d_max]
    if not edges or edges[-1] < d_max:
        edges.append(d_max)
    return edges


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--root", type=str, default="/root/autodl-tmp/FLSea")
    p.add_argument("--scene", type=str, default=None)
    p.add_argument("--out", type=str, default="/root/autodl-tmp/viz_depth")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--use", type=str, default="auto",
                   choices=["auto", "model", "ema", "swa"])
    p.add_argument("--color-norm", action="store_true",
                   help="P8_1 不需要开；如评估 P7_1 再开")
    p.add_argument("--color-norm-target", type=str, default="rock_garden1")
    p.add_argument("--val-mode", type=str, default="uniform",
                   choices=["tail", "uniform", "block"])
    args = p.parse_args()

    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = state["args"]
    scenes = a.get("scenes", [a.get("scene", "rock_garden1")])
    scene = args.scene or scenes[0]
    d_min, d_max = a["depth_min"], a["depth_max"]
    norm = a.get("norm", "gn")

    model = build_depth_model(a["backbone"], pretrained=False,
                              d_min=d_min, d_max=d_max, norm=norm)

    if args.use == "swa" or (args.use == "auto" and state.get("epoch") == "swa"):
        sd = state["model"]; tag = "swa"
    elif args.use == "ema" or (args.use == "auto" and a.get("use_ema")
                              and state.get("ema")):
        sd = state["ema"]; tag = "ema"
    else:
        sd = state["model"]; tag = "model"

    model.load_state_dict(sd)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    print(f"ckpt: {args.ckpt}")
    print(f"use : {tag}, scene={scene}, d=[{d_min},{d_max}], norm={norm}")
    print(f"color_norm={args.color_norm}, val_mode={args.val_mode}")

    _, loader = get_depth_loader(
        Path(args.root), [scene], "val",
        crop_size=tuple(a["crop_size"]), batch_size=1, workers=2,
        depth_min=d_min, depth_max=d_max,
        val_mode=args.val_mode,
        color_norm=args.color_norm,
        color_norm_target=args.color_norm_target)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i, (rgb, gt, valid, name) in enumerate(loader):
            if i >= args.n:
                break
            pred = get_final_depth(model(rgb.to(device))).cpu()
            rgb_np = rgb[0].permute(1, 2, 0).numpy().clip(0, 1)
            gt_np = gt[0, 0].numpy()
            pred_np = pred[0, 0].numpy()
            v_np = valid[0, 0].numpy()
            err_np = np.abs(pred_np - gt_np) / np.maximum(gt_np, 1e-3) * v_np

            fig, axes = plt.subplots(1, 4, figsize=(20, 4))
            axes[0].imshow(rgb_np); axes[0].set_title("RGB"); axes[0].axis("off")
            im1 = axes[1].imshow(gt_np, cmap="viridis", vmin=0, vmax=d_max)
            axes[1].set_title("GT depth (m)"); axes[1].axis("off")
            plt.colorbar(im1, ax=axes[1], fraction=0.046)
            im2 = axes[2].imshow(pred_np, cmap="viridis", vmin=0, vmax=d_max)
            axes[2].set_title("Pred depth (m)"); axes[2].axis("off")
            plt.colorbar(im2, ax=axes[2], fraction=0.046)
            im3 = axes[3].imshow(err_np, cmap="hot", vmin=0, vmax=0.5)
            axes[3].set_title("AbsRel err"); axes[3].axis("off")
            plt.colorbar(im3, ax=axes[3], fraction=0.046)
            fig.tight_layout()
            fig.savefig(out / f"{i:02d}_{name[0]}.png", dpi=100)
            plt.close(fig)
            print(f"saved {out / f'{i:02d}_{name[0]}.png'}", flush=True)

    edges = build_buckets(d_max)
    print(f"\n=== 按 GT 深度分桶的 AbsRel ({scene}) ===")
    sums = np.zeros(len(edges) - 1)
    cnts = np.zeros(len(edges) - 1)
    with torch.no_grad():
        for rgb, gt, valid, _ in loader:
            pred = get_final_depth(model(rgb.to(device))).cpu()
            v = valid[0, 0].numpy() > 0
            g = gt[0, 0].numpy()
            pr = pred[0, 0].numpy()
            err = np.abs(pr - g) / np.maximum(g, 1e-3)
            for j in range(len(edges) - 1):
                m = v & (g >= edges[j]) & (g < edges[j + 1])
                sums[j] += err[m].sum()
                cnts[j] += m.sum()
    weighted_sum, weighted_total = 0.0, 0.0
    for j in range(len(edges) - 1):
        if cnts[j] > 0:
            print(f"  [{edges[j]:.1f}, {edges[j+1]:.1f}) m : "
                  f"AbsRel={sums[j]/cnts[j]:.4f}  pixels={int(cnts[j])}")
            weighted_sum += sums[j]
            weighted_total += cnts[j]
    if weighted_total > 0:
        print(f"  weighted AbsRel = {weighted_sum/weighted_total:.4f} "
              f"(total pixels={int(weighted_total)})")


if __name__ == "__main__":
    main()