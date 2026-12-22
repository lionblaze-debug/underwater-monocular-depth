import argparse
from pathlib import Path

import numpy as np
import torch

from dataset_depth import load_rgb_tiff


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default="/root/autodl-tmp/FLSea")
    p.add_argument("--scenes", type=str, nargs="+",
                   default=["rock_garden1", "rock_garden2"])
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--out", type=str, default="/root/autodl-tmp/rgb_stats.pt")
    args = p.parse_args()

    stats = {}
    for scene in args.scenes:
        img_dir = Path(args.root) / scene / "imgs" / "LFT"
        files = sorted(img_dir.glob("*.tif"))[:args.num_samples]
        print(f"\n=== {scene} ({len(files)} sampled) ===")

        means, stds, mins, maxs = [], [], [], []
        for f in files:
            rgb = load_rgb_tiff(f)  # [3, H, W], float32, [0,1]
            means.append(rgb.mean(dim=(1, 2)))
            stds.append(rgb.std(dim=(1, 2)))
            mins.append(rgb.amin(dim=(1, 2)))
            maxs.append(rgb.amax(dim=(1, 2)))

        mean = torch.stack(means).mean(0)
        std = torch.stack(stds).mean(0)
        stats[scene] = {"mean": mean, "std": std}
        print(f"  mean (R,G,B): {mean.tolist()}")
        print(f"  std  (R,G,B): {std.tolist()}")
        print(f"  min  (avg):   {torch.stack(mins).mean(0).tolist()}")
        print(f"  max  (avg):   {torch.stack(maxs).mean(0).tolist()}")

    # 两两对比
    print("\n=== 场景间差异 ===")
    scenes = list(stats.keys())
    for i in range(len(scenes)):
        for j in range(i + 1, len(scenes)):
            s1, s2 = scenes[i], scenes[j]
            m1, m2 = stats[s1]["mean"], stats[s2]["mean"]
            diff = (m1 - m2).abs()
            print(f"  {s1} vs {s2}: |Δmean| = {diff.tolist()} "
                  f"(max={diff.max():.4f})")

    torch.save(stats, args.out)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()