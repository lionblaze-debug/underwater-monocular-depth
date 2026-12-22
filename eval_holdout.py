from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dataset_depth import load_depth_tiff, load_rgb_tiff
from model_depth import build_depth_model, get_final_depth

# 全分辨率对齐：720 不能被 32 整除（resnet18 编码器 /32 后与解码器 cat 尺寸不符），
# crop704 取中心 704x1280（丢上下各 8 行，2.2%），pad720 用 replicate 补到 736 再裁回。


def load_scene_pairs(root: Path, scene: str):
    img_dir = root / scene / "imgs" / "LFT"
    depth_dir = root / scene / "depth" / "LFT"
    depth_files = {p.stem: p for p in sorted(depth_dir.glob("*.tif"))}
    bad = set()
    bp = os.environ.get("HS_BAD_DEPTH_LIST")
    if bp and Path(bp).exists():
        bad = {ln.strip() for ln in Path(bp).read_text().splitlines() if ln.strip()}
    pairs = []
    for img_path in sorted(img_dir.glob("*.tif")):
        stem = f"{img_path.stem}_abs_depth"
        if stem in depth_files:
            if str(depth_files[stem]) in bad:
                continue
            pairs.append((img_path, depth_files[stem]))
    return sorted(pairs, key=lambda x: x[0].stem)


class HoldoutEvalDataset(Dataset):
    def __init__(self, pairs, protocol, depth_min, depth_max):
        self.pairs = pairs
        self.protocol = protocol
        self.depth_min = depth_min
        self.depth_max = depth_max

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, depth_path = self.pairs[idx]
        rgb = load_rgb_tiff(img_path)
        depth = load_depth_tiff(depth_path)
        if rgb.shape[-2:] != depth.shape[-2:]:
            depth = F.interpolate(depth.unsqueeze(0), size=rgb.shape[-2:],
                                  mode="nearest").squeeze(0)
        valid = ((depth > self.depth_min) & (depth < self.depth_max)).float()
        depth = depth.clamp(self.depth_min, self.depth_max) * valid

        H, W = rgb.shape[-2:]
        if self.protocol == "center320":
            ch, cw = 320, 640
            top, left = (H - ch) // 2, (W - cw) // 2
            rgb = rgb[:, top:top + ch, left:left + cw]
            depth = depth[:, top:top + ch, left:left + cw]
            valid = valid[:, top:top + ch, left:left + cw]
            pad = None
        elif self.protocol == "crop704":
            ch, cw = 704, 1280
            top, left = (H - ch) // 2, (W - cw) // 2
            rgb = rgb[:, top:top + ch, left:left + cw]
            depth = depth[:, top:top + ch, left:left + cw]
            valid = valid[:, top:top + ch, left:left + cw]
            pad = None
        elif self.protocol == "pad720":
            pad_top = (32 - H % 32) % 32 // 2
            pad_bot = (32 - H % 32) % 32 - pad_top
            rgb = F.pad(rgb.unsqueeze(0), (0, 0, pad_top, pad_bot),
                        mode="replicate").squeeze(0)
            depth = F.pad(depth.unsqueeze(0), (0, 0, pad_top, pad_bot)).squeeze(0)
            valid = F.pad(valid.unsqueeze(0), (0, 0, pad_top, pad_bot)).squeeze(0)
            pad = (pad_top, pad_bot, H)
        else:
            raise ValueError(self.protocol)
        return rgb, depth, valid, img_path.stem, pad


def collate(batch):
    rgb, depth, valid, stems, pads = zip(*batch)
    return (torch.stack(rgb), torch.stack(depth), torch.stack(valid), stems, pads[0])


@torch.no_grad()
def evaluate(model, loader, device):
    sums = dict(abs_rel=0.0, sq_rel=0.0, rmse=0.0, rmse_log=0.0,
                d1=0.0, d2=0.0, d3=0.0,
                abs_rel_al=0.0, rmse_al=0.0, d1_al=0.0, silog=0.0)
    n = 0
    n_skip = 0
    for rgb, gt, valid, _, pad in loader:
        rgb = rgb.to(device)
        gt = gt.to(device)
        valid = valid.to(device)
        pred = get_final_depth(model(rgb))
        m = valid.bool()
        for i in range(pred.shape[0]):
            mi = m[i]
            if mi.sum() < 100:
                n_skip += 1
                continue
            p = pred[i][mi].clamp(min=1e-3)
            g = gt[i][mi].clamp(min=1e-3)
            th = torch.max(p / g, g / p)
            sums["abs_rel"] += ((p - g).abs() / g).mean().item()
            sums["sq_rel"] += (((p - g) ** 2) / g).mean().item()
            sums["rmse"] += torch.sqrt(((p - g) ** 2).mean()).item()
            lg = torch.log(p) - torch.log(g)
            sums["rmse_log"] += torch.sqrt((lg ** 2).mean()).item()
            sums["silog"] += torch.sqrt(
                (lg ** 2).mean() - lg.mean() ** 2).item()
            sums["d1"] += (th < 1.25).float().mean().item()
            sums["d2"] += (th < 1.25 ** 2).float().mean().item()
            sums["d3"] += (th < 1.25 ** 3).float().mean().item()

            # 中值尺度对齐：把预测乘上 median(GT)/median(pred)，只消除全局尺度差
            s = torch.median(g) / torch.median(p)
            pa = (p * s).clamp(min=1e-3)
            tha = torch.max(pa / g, g / pa)
            sums["abs_rel_al"] += ((pa - g).abs() / g).mean().item()
            sums["rmse_al"] += torch.sqrt(((pa - g) ** 2).mean()).item()
            sums["d1_al"] += (tha < 1.25).float().mean().item()
            n += 1
    n = max(n, 1)
    out = {k: v / n for k, v in sums.items()}
    out["n_frames"] = n
    out["n_skip"] = n_skip
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--root", type=str, default="/project/liuziang/datasets/FLSea")
    p.add_argument("--scenes", type=str, nargs="+",
                   default=["rock_garden1", "rock_garden2", "canyon1", "canyon2"])
    p.add_argument("--protocols", type=str, nargs="+",
                   default=["center320", "crop704", "pad720"])
    p.add_argument("--subsets", type=str, nargs="+", default=["uniform5", "all"])
    p.add_argument("--use", type=str, default="ema",
                   choices=["model", "ema", "swa"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=str, default=None)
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
            sd = ck["model"]
    elif args.use == "ema" and ck.get("ema"):
        sd = ck["ema"]
    else:
        sd = ck["model"]
    model.load_state_dict(sd)
    model.eval()

    print(f"ckpt: {args.ckpt}")
    print(f"use: {args.use}  epoch={ck.get('epoch')}  "
          f"d=[{a['depth_min']},{a['depth_max']}]  norm={a.get('norm')}  "
          f"train_scenes={a.get('scenes')}")
    print(f"eval_scenes: {args.scenes}")
    print()

    results = {}
    if args.out and Path(args.out).exists():
        try:
            results = json.loads(Path(args.out).read_text())
            done = sum(len(v) for s in results.values() for v in s.values())
            print(f"resume: 已有 {done} 个组合结果，跳过重算")
        except Exception as e:  # 损坏则重来
            print(f"resume: 读取失败({e})，忽略旧结果")
            results = {}

    def dump():
        if args.out:
            tmp = Path(args.out).with_suffix(".part")
            tmp.write_text(json.dumps(results, indent=2))
            tmp.replace(args.out)

    for scene in args.scenes:
        pairs_all = load_scene_pairs(Path(args.root), scene)
        subsets = {}
        if "uniform5" in args.subsets:
            subsets["uniform5"] = [p for i, p in enumerate(pairs_all) if i % 5 == 0]
        if "all" in args.subsets:
            subsets["all"] = pairs_all
        results.setdefault(scene, {})
        for subset, pairs in subsets.items():
            results[scene].setdefault(subset, {})
            for proto in args.protocols:
                if proto in results[scene][subset]:
                    print(f"[{scene:>12s}][{subset:>8s}][{proto:>9s}] skip (已有)")
                    continue
                bs = args.batch_size if proto == "center320" else 2
                ds = HoldoutEvalDataset(pairs, proto, a["depth_min"], a["depth_max"])
                loader = DataLoader(ds, batch_size=bs, shuffle=False,
                                    num_workers=args.workers, pin_memory=True,
                                    collate_fn=collate)
                t0 = time.time()
                m = evaluate(model, loader, device)
                results[scene][subset][proto] = m
                print(f"[{scene:>12s}][{subset:>8s}][{proto:>9s}] "
                      f"n={m['n_frames']:4d} skip={m['n_skip']:3d} | "
                      f"AbsRel={m['abs_rel']:.4f} RMSE={m['rmse']:.4f} "
                      f"δ1={m['d1']:.4f} δ2={m['d2']:.4f} δ3={m['d3']:.4f} "
                      f"RMSElog={m['rmse_log']:.4f} SiLog={m['silog']:.4f} | "
                      f"对齐后 AbsRel={m['abs_rel_al']:.4f} "
                      f"RMSE={m['rmse_al']:.4f} δ1={m['d1_al']:.4f} | "
                      f"{time.time()-t0:.0f}s", flush=True)
                dump()

    dump()
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
