"""
【历史自监督分支，已不维护】

本文件保留自早期自监督实验，内置独立的一套 ResNetEncoder / DepthDecoder，
依赖的 checkpoint 必须含 `ckpt["depth"]`，与当前 `train_depth.py` 产出的
有监督 checkpoint（`ckpt["model"]` / `ckpt["ema"]` / `ckpt["swa_model"]`）
不兼容。输出的 DDR / EAS / SRC 等是无参考图像质量指标，没有 GT 时不计算
AbsRel / RMSE / δ1–δ3。

有监督评估请用：
  - eval_ckpt.py        FLSea 验证集 AbsRel / RMSE / δ1–δ3
  - eval_multi_scene.py 按场景分别评估
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as tvm


# ===========================================================================
# Dataset
# ===========================================================================
class UVMultiEvalDataset(Dataset):
    def __init__(self, root, split, video_ids, crop_size=(320, 640),
                 frame_gap=1, sample_stride=1):
        self.root = Path(root) / split
        self.crop_h, self.crop_w = crop_size
        self.frame_gap = frame_gap
        self.samples = []

        for vid in video_ids:
            seq_dir = self.root / vid / "sequence"
            if not seq_dir.exists():
                continue
            frames = sorted(seq_dir.glob("*.jpg"))
            if len(frames) < 2:
                continue
            for t in range(0, len(frames) - frame_gap, sample_stride):
                self.samples.append((frames[t], frames[t + frame_gap]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p_t, p_t1 = self.samples[idx]

        I_t = np.asarray(
            Image.open(p_t).convert("RGB").resize(
                (self.crop_w, self.crop_h), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        I_t1 = np.asarray(
            Image.open(p_t1).convert("RGB").resize(
                (self.crop_w, self.crop_h), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0

        return (
            torch.from_numpy(I_t.copy()).permute(2, 0, 1),
            torch.from_numpy(I_t1.copy()).permute(2, 0, 1),
        )


# ===========================================================================
# Model（与训练一致）
# ===========================================================================
class ResNetEncoder(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = tvm.resnet18(weights=weights)
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.num_ch = [64, 64, 128, 256, 512]

    def forward(self, x):
        feats = []
        x = self.layer0(x); feats.append(x)
        x = self.layer1(x); feats.append(x)
        x = self.layer2(x); feats.append(x)
        x = self.layer3(x); feats.append(x)
        x = self.layer4(x); feats.append(x)
        return feats


class DepthDecoder(nn.Module):
    def __init__(self, enc_ch):
        super().__init__()
        self.up4 = nn.ConvTranspose2d(enc_ch[4], 256, 3, 2, 1, 1)
        self.conv4 = self._blk(256 + enc_ch[3], 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 3, 2, 1, 1)
        self.conv3 = self._blk(128 + enc_ch[2], 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 3, 2, 1, 1)
        self.conv2 = self._blk(64 + enc_ch[1], 64)
        self.conv1 = self._blk(64 + enc_ch[0], 32)
        self.up0 = nn.ConvTranspose2d(32, 16, 3, 2, 1, 1)
        self.out = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _blk(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ELU(inplace=True),
        )

    def forward(self, feats):
        x = self.up4(feats[4]); x = self.conv4(torch.cat([x, feats[3]], 1))
        x = self.up3(x); x = self.conv3(torch.cat([x, feats[2]], 1))
        x = self.up2(x); x = self.conv2(torch.cat([x, feats[1]], 1))
        x = self.conv1(torch.cat([x, feats[0]], 1))
        x = self.up0(x)
        return self.out(x)


# ===========================================================================
# 基础算子
# ===========================================================================
def to_gray(img):
    return img.mean(axis=-1)


def sobel(img):
    from scipy.ndimage import sobel as ndsobel
    gx = ndsobel(img, axis=1)
    gy = ndsobel(img, axis=0)
    return np.sqrt(gx ** 2 + gy ** 2)


def laplacian(img):
    from scipy.ndimage import laplace
    return np.abs(laplace(img))


def pearson(a, b, mask=None):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    if mask is not None:
        m = mask.ravel().astype(bool)
        a = a[m]
        b = b[m]
    if a.size < 10:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    if denom < 1e-12:
        return float("nan")
    return float((a * b).sum() / denom)


def color_saturation(rgb):
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    return (mx - mn) / (mx + 1e-6)


# ===========================================================================
# 核心：无 GT 的深度质量评估
# ===========================================================================
def evaluate_depth_quality(rgb: np.ndarray, depth: np.ndarray) -> dict:
    H, W = depth.shape
    valid = np.isfinite(depth) & (depth > 1e-6)
    if valid.sum() < 100:
        return {"ok": False, "reason": "too few valid pixels"}

    d = depth.copy()
    d[~valid] = np.median(d[valid])

    p5_raw, p95_raw = np.percentile(d[valid], [5, 95])
    d_norm = np.clip((d - p5_raw) / (p95_raw - p5_raw + 1e-6), 0, 1)
    d_norm[~valid] = 0

    ddr = float(p95_raw - p5_raw)
    ddr_ratio = float((p95_raw - p5_raw) / (p95_raw + 1e-6))

    hist, _ = np.histogram(d[valid], bins=64, range=(p5_raw, p95_raw + 1e-6))
    hist = hist / (hist.sum() + 1e-6)
    entropy = float(-(hist * np.log2(hist + 1e-12)).sum())

    rgb_gray = to_gray(rgb)
    rgb_edges = sobel(rgb_gray)
    dep_edges = sobel(d_norm)

    eas = pearson(rgb_edges, dep_edges, valid)

    rgb_edge_thr = np.percentile(rgb_edges, 90)
    strong_rgb_edge = (rgb_edges > rgb_edge_thr) & valid
    depth_grad_at_rgb_edges = (
        float(dep_edges[strong_rgb_edge].mean())
        if strong_rgb_edge.sum() > 50 else float("nan")
    )

    rgb_smooth_thr = np.percentile(rgb_edges, 30)
    smooth_mask = (rgb_edges < rgb_smooth_thr) & valid
    src = (
        float(dep_edges[smooth_mask].mean())
        if smooth_mask.sum() > 100 else float("nan")
    )

    sat = color_saturation(rgb)
    fg_mask = (
        (rgb_edges > np.percentile(rgb_edges, 80))
        & (sat > np.percentile(sat, 50))
        & valid
    )
    bg_mask = (rgb_edges < np.percentile(rgb_edges, 20)) & valid

    fg_depth = float(d[fg_mask].mean()) if fg_mask.sum() > 50 else float("nan")
    bg_depth = float(d[bg_mask].mean()) if bg_mask.sum() > 50 else float("nan")
    fsr = (
        bg_depth / (fg_depth + 1e-6)
        if not np.isnan(fg_depth) and not np.isnan(bg_depth)
        else float("nan")
    )

    bw = max(W // 20, 4)
    bh = max(H // 20, 4)
    border = np.concatenate([
        d_norm[:, :bw].ravel(), d_norm[:, -bw:].ravel(),
        d_norm[:bh, :].ravel(), d_norm[-bh:, :].ravel(),
    ])
    center = d_norm[bh:-bh, bw:-bw].ravel()
    border_var = float(border.std())
    center_var = float(center.std())
    pas = border_var / (center_var + 1e-6)

    dgv = float(dep_edges[valid].std())
    lap = laplacian(d_norm)
    lap_noise = float(lap[valid].mean())

    fg_rgb_mask = (
        (rgb_edges > np.percentile(rgb_edges, 85))
        & (sat > np.percentile(sat, 40))
    )
    fg_rgb_width = float(fg_rgb_mask.sum() / H)
    near_mask = d_norm < 0.3
    near_width = float((near_mask & valid).sum() / valid.sum())
    expansion_ratio = near_width / (fg_rgb_width + 1e-6)

    return {
        "ok": True,
        "ddr": ddr,
        "ddr_ratio": ddr_ratio,
        "entropy": entropy,
        "eas": eas,
        "depth_grad_at_rgb_edges": depth_grad_at_rgb_edges,
        "src": src,
        "fg_depth": fg_depth,
        "bg_depth": bg_depth,
        "fsr": fsr,
        "pas": pas,
        "dgv": dgv,
        "lap_noise": lap_noise,
        "expansion_ratio": expansion_ratio,
        "valid_ratio": float(valid.mean()),
        "depth_p5": float(p5_raw),
        "depth_p95": float(p95_raw),
    }


# ===========================================================================
# 指标解读
# ===========================================================================
def grade_metrics(m: dict) -> dict:
    def g(v, good_lo, ok_lo, good_hi=None, ok_hi=None):
        if np.isnan(v):
            return "N/A"
        if good_hi is not None:
            if good_lo <= v <= good_hi:
                return "GOOD"
            if ok_hi is not None and ok_lo <= v <= ok_hi:
                return "OK"
        else:
            if v >= good_lo:
                return "GOOD"
            if v >= ok_lo:
                return "OK"
        return "BAD"

    return {
        "DDR": g(m["ddr"], 5.0, 2.0),
        "Entropy": g(m["entropy"], 4.0, 2.5),
        "EAS": g(m["eas"], 0.3, 0.1),
        "DepthGrad@RGBEdge": g(m["depth_grad_at_rgb_edges"], 0.05, 0.02),
        "SRC": g(m["src"], 0.0, 0.0, 0.05, 0.10),
        "FSR": g(m["fsr"], 1.2, 1.05, 3.0, 5.0),
        "PAS": g(m["pas"], 0.5, 0.3, 2.0, 5.0),
        "DGV": g(m["dgv"], 0.0, 0.0, 0.3, 0.6),
        "LapNoise": g(m["lap_noise"], 0.0, 0.0, 0.05, 0.10),
        "ExpansionRatio": g(m["expansion_ratio"], 0.3, 0.15, 3.0, 5.0),
    }


# ===========================================================================
# 内参构建（与训练一致，FOV=96°）
# ===========================================================================
def build_intrinsics(crop_size, fov_h_deg=96.0, orig_size=(1280, 720), device="cpu"):
    H, W = crop_size
    ORIG_W, ORIG_H = orig_size
    f_orig = (ORIG_W / 2.0) / math.tan(math.radians(fov_h_deg / 2.0))
    sx = W / ORIG_W
    sy = H / ORIG_H
    fx = f_orig * sx
    fy = f_orig * sy
    cx = W / 2.0
    cy = H / 2.0
    K = torch.tensor([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1.0],
    ], dtype=torch.float32, device=device)
    return K, {"f_orig": f_orig, "fx": fx, "fy": fy, "cx": cx, "cy": cy}


# ===========================================================================
# Main
# ===========================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="/root/autodl-tmp/UVMulti")
    parser.add_argument("--ckpt", type=str, default="/root/autodl-tmp/ckpt_depth/best.pt")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--crop-size", type=int, nargs=2, default=[320, 640])
    parser.add_argument("--frame-gap", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--output-json", type=str,
                        default="/root/autodl-tmp/depth_quality.json")

    # ---- 内参参数 ----
    parser.add_argument("--fov-h", type=float, default=96.0)
    parser.add_argument("--orig-w", type=int, default=1280)
    parser.add_argument("--orig-h", type=int, default=720)

    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")

    root = Path(args.root)
    video_ids = sorted([p.name for p in (root / args.split).iterdir() if p.is_dir()])
    print(f"{args.split} videos: {len(video_ids)}")

    dataset = UVMultiEvalDataset(
        root, args.split, video_ids,
        crop_size=tuple(args.crop_size),
        frame_gap=args.frame_gap,
        sample_stride=args.sample_stride,
    )
    if args.max_samples > 0:
        dataset.samples = dataset.samples[:args.max_samples]
    print(f"Samples: {len(dataset)}")

    if len(dataset) == 0:
        print("[FATAL] no samples found")
        return

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=(device.type == "cuda"))

    encoder = ResNetEncoder(pretrained=False)
    decoder = DepthDecoder(encoder.num_ch)
    depth_net = nn.Module()
    depth_net.encoder = encoder
    depth_net.decoder = decoder
    depth_net.to(device)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    if "depth" not in ckpt:
        raise SystemExit(
            f"[legacy] {args.ckpt} 不含 'depth' 键，说明它是当前有监督仓库的 "
            f"checkpoint。本脚本是旧自监督分支，无法加载；"
            f"请改用 eval_ckpt.py 或 eval_multi_scene.py。")
    depth_net.load_state_dict(ckpt["depth"])
    depth_net.eval()

    # 打印内参（与训练一致）
    K, K_info = build_intrinsics(
        crop_size=tuple(args.crop_size),
        fov_h_deg=args.fov_h,
        orig_size=(args.orig_w, args.orig_h),
        device=device,
    )
    print(f"Loaded: {args.ckpt} (epoch={ckpt.get('epoch')})")
    print(f"Intrinsics (FOV={args.fov_h}°): fx={K_info['fx']:.2f}, fy={K_info['fy']:.2f}")

    all_metrics = []
    all_grades = []

    with torch.no_grad():
        for batch_idx, (I_t, I_t1) in enumerate(loader):
            I_t = I_t.to(device)
            disp = depth_net.decoder(depth_net.encoder(I_t))
            depth = (1.0 / disp.clamp(min=1e-3)).clamp(0.1, 100.0)

            rgb_np = I_t.permute(0, 2, 3, 1).cpu().numpy()
            dep_np = depth[:, 0].cpu().numpy()

            for b in range(rgb_np.shape[0]):
                m = evaluate_depth_quality(rgb_np[b], dep_np[b])
                if m.get("ok"):
                    all_metrics.append(m)
                    all_grades.append(grade_metrics(m))

            if (batch_idx + 1) % 20 == 0:
                print(f"  processed {batch_idx + 1} batches", flush=True)

    if not all_metrics:
        print("[FATAL] no valid samples")
        return

    keys = [
        ("ddr", "DDR", "深度动态范围 P95-P5，>5 GOOD"),
        ("entropy", "Entropy", "深度直方图熵，>4 GOOD"),
        ("eas", "EAS", "深度梯度 vs RGB 梯度相关性，>0.3 GOOD"),
        ("depth_grad_at_rgb_edges", "DepthGrad@RGBEdge", "RGB 强边缘处深度梯度（归一化），>0.05 GOOD"),
        ("src", "SRC", "均匀 RGB 区域深度梯度（归一化），<0.05 GOOD"),
        ("fsr", "FSR", "背景深度/前景深度，>1.2 GOOD"),
        ("pas", "PAS", "边界/中心深度方差比，0.5~2 GOOD"),
        ("dgv", "DGV", "深度梯度方差（归一化），<0.3 GOOD"),
        ("lap_noise", "LapNoise", "Laplacian 噪声（归一化），<0.05 GOOD"),
        ("expansion_ratio", "ExpansionRatio", "近处区域占比/RGB前景占比，0.3~3 GOOD"),
    ]

    print()
    print("=" * 100)
    print(f"DEPTH QUALITY EVALUATION  ({len(all_metrics)} samples)  [normalized gradient metrics]")
    print("=" * 100)
    print(f"{'Metric':<22s} {'Mean':>10s} {'Std':>10s} {'Median':>10s}   Grade  Meaning")
    print("-" * 100)

    for key, name, desc in keys:
        vals = np.array([m[key] for m in all_metrics])
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        grade_counts = {"GOOD": 0, "OK": 0, "BAD": 0}
        for g in all_grades:
            gc = g[name]
            if gc in grade_counts:
                grade_counts[gc] += 1
        n = len(all_grades)
        grade_str = (
            f"G:{grade_counts['GOOD']/n*100:.0f}% "
            f"O:{grade_counts['OK']/n*100:.0f}% "
            f"B:{grade_counts['BAD']/n*100:.0f}%"
        )
        print(
            f"{name:<22s} "
            f"{vals.mean():>10.4f} {vals.std():>10.4f} {np.median(vals):>10.4f}   "
            f"{grade_str}  {desc}"
        )

    print()
    print("=" * 100)
    print("INTERPRETATION")
    print("=" * 100)

    mean_eas = float(np.nanmean([m["eas"] for m in all_metrics]))
    mean_src = float(np.nanmean([m["src"] for m in all_metrics]))
    mean_fsr = float(np.nanmean([m["fsr"] for m in all_metrics]))
    mean_pas = float(np.nanmean([m["pas"] for m in all_metrics]))
    mean_exp = float(np.nanmean([m["expansion_ratio"] for m in all_metrics]))
    mean_ddr = float(np.nanmean([m["ddr"] for m in all_metrics]))
    mean_lap = float(np.nanmean([m["lap_noise"] for m in all_metrics]))

    issues = []

    if mean_ddr < 2.0:
        issues.append(f"DDR={mean_ddr:.2f}: 深度动态范围过小，模型可能坍缩")
    elif mean_ddr < 5.0:
        issues.append(f"DDR={mean_ddr:.2f}: 深度动态范围偏小")

    if mean_eas < 0.1:
        issues.append(f"EAS={mean_eas:.2f}: 深度边界与 RGB 边界几乎无关")
    elif mean_eas < 0.3:
        issues.append(f"EAS={mean_eas:.2f}: 深度边界与 RGB 边界相关性中等")

    if mean_src > 0.10:
        issues.append(f"SRC={mean_src:.3f}: 均匀区域深度噪声大")
    elif mean_src > 0.05:
        issues.append(f"SRC={mean_src:.3f}: 均匀区域有轻微噪声")

    if mean_fsr < 1.05:
        issues.append(f"FSR={mean_fsr:.2f}: 前背景深度几乎一致，层次模糊")
    elif mean_fsr < 1.2:
        issues.append(f"FSR={mean_fsr:.2f}: 远近分离度偏弱")

    if mean_pas > 5.0:
        issues.append(f"PAS={mean_pas:.2f}: 边界有严重 padding 伪影")
    elif mean_pas > 2.0:
        issues.append(f"PAS={mean_pas:.2f}: 边界有 padding 伪影")

    if mean_exp > 5.0:
        issues.append(f"ExpansionRatio={mean_exp:.2f}: 近处区域横向膨胀严重")
    elif mean_exp > 3.0:
        issues.append(f"ExpansionRatio={mean_exp:.2f}: 近处区域有膨胀倾向")
    elif mean_exp < 0.15:
        issues.append(f"ExpansionRatio={mean_exp:.2f}: 近处区域几乎不存在（深度可能坍缩）")

    if mean_lap > 0.10:
        issues.append(f"LapNoise={mean_lap:.3f}: 深度图噪声过大")

    if not issues:
        print("  ✅ No major issues detected. Depth looks reasonable.")
    else:
        print(f"  ⚠️  {len(issues)} issue(s) detected:")
        for i, issue in enumerate(issues, 1):
            print(f"    {i}. {issue}")

    print()
    print(f"Details saved to: {args.output_json}")
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_samples": len(all_metrics),
                "K_info": K_info,
                "fov_h": args.fov_h,
                "mean_metrics": {
                    k: float(np.nanmean([m[k] for m in all_metrics]))
                    for k, _, _ in keys
                },
                "issues": issues,
            },
            f, indent=2, ensure_ascii=False,
        )


if __name__ == "__main__":
    main()