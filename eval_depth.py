"""
【历史自监督分支，已不维护】

本文件保留自早期自监督（单目 + 位姿）实验，内置独立的一套
ResNetEncoder / DepthDecoder / PoseDecoder，依赖的 checkpoint 必须含
`ckpt["depth"]` 与 `ckpt["pose"]`，与当前 `train_depth.py` 产出的有监督
checkpoint（`ckpt["model"]` / `ckpt["ema"]` / `ckpt["swa_model"]`）不兼容。
它只输出 warp 光度 L1，不计算 AbsRel / RMSE / δ1–δ3。

有监督评估请用：
  - eval_ckpt.py        FLSea 验证集 AbsRel / RMSE / δ1–δ3
  - eval_multi_scene.py 按场景分别评估
"""
from __future__ import annotations

import argparse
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
        self.bad_files = set()
        self.n_with_depth = 0

        for vid in video_ids:
            seq_dir = self.root / vid / "sequence"
            dep_dir = self.root / vid / "depth"
            if not seq_dir.exists():
                continue
            frames = sorted(seq_dir.glob("*.jpg"))
            if len(frames) < 2:
                continue
            has_depth = dep_dir.exists()
            if has_depth:
                self.n_with_depth += 1
            for t in range(0, len(frames) - frame_gap, sample_stride):
                stem = frames[t].stem
                dep_path = (dep_dir / f"{stem}.tif") if has_depth else None
                if dep_path is not None and not dep_path.exists():
                    dep_path = None
                self.samples.append((frames[t], frames[t + frame_gap], dep_path))

    def __len__(self):
        return len(self.samples)

    def _load_rgb(self, path):
        try:
            img = Image.open(path).convert("RGB")
            return np.asarray(img, dtype=np.float32) / 255.0
        except Exception:
            self.bad_files.add(str(path))
            return None

    def _load_depth(self, path):
        try:
            arr = np.asarray(Image.open(path), dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[..., 0]
            return arr
        except Exception:
            return None

    def __getitem__(self, idx):
        p_t, p_t1, p_dep = self.samples[idx]

        I_t_full = self._load_rgb(p_t)
        I_t1_full = self._load_rgb(p_t1)
        if I_t_full is None:
            I_t_full = np.zeros((720, 1280, 3), dtype=np.float32)
        if I_t1_full is None:
            I_t1_full = np.zeros((720, 1280, 3), dtype=np.float32)

        H, W = I_t_full.shape[:2]

        # depth
        if p_dep is not None:
            d_full = self._load_depth(p_dep)
            if d_full is None:
                d_full = np.zeros((H, W), dtype=np.float32)
                valid_full = np.zeros((H, W), dtype=np.float32)
            else:
                valid_full = (np.isfinite(d_full) & (d_full > 1e-6)).astype(np.float32)
        else:
            d_full = np.zeros((H, W), dtype=np.float32)
            valid_full = np.zeros((H, W), dtype=np.float32)

        # resize 到 crop_size（保持全图，不是裁剪）
        ch, cw = self.crop_h, self.crop_w
        I_t = np.asarray(
            Image.fromarray((I_t_full * 255).astype(np.uint8)).resize((cw, ch), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        I_t1 = np.asarray(
            Image.fromarray((I_t1_full * 255).astype(np.uint8)).resize((cw, ch), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        d = np.asarray(
            Image.fromarray(d_full.astype(np.float32)).resize((cw, ch), Image.NEAREST),
            dtype=np.float32,
        )
        valid = np.asarray(
            Image.fromarray(valid_full.astype(np.float32)).resize((cw, ch), Image.NEAREST),
            dtype=np.float32,
        )

        return (
            torch.from_numpy(I_t.copy()).permute(2, 0, 1),
            torch.from_numpy(I_t1.copy()).permute(2, 0, 1),
            torch.from_numpy(d.copy()).unsqueeze(0),
            torch.from_numpy(valid.copy()).unsqueeze(0),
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


class PoseEncoder(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = tvm.resnet18(weights=weights)
        self.conv1 = nn.Conv2d(6, 64, 7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            self.conv1.weight[:, :3] = resnet.conv1.weight
            self.conv1.weight[:, 3:] = 0.0
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class PoseDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = PoseEncoder(pretrained=False)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, 6)

    def forward(self, I_t, I_t1):
        x = torch.cat([I_t, I_t1], dim=1)
        f = self.encoder(x)
        f = self.pool(f).flatten(1)
        return self.fc(f) * 0.01


# ===========================================================================
# Geometry
# ===========================================================================
def pose_to_mat(pose6):
    B = pose6.shape[0]
    rx, ry, rz = pose6[:, 0], pose6[:, 1], pose6[:, 2]
    tx, ty, tz = pose6[:, 3], pose6[:, 4], pose6[:, 5]
    one = torch.ones_like(rx)
    zero = torch.zeros_like(rx)
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)
    Rx = torch.stack([torch.stack([one, zero, zero], -1),
                      torch.stack([zero, cx, -sx], -1),
                      torch.stack([zero, sx, cx], -1)], -2)
    Ry = torch.stack([torch.stack([cy, zero, sy], -1),
                      torch.stack([zero, one, zero], -1),
                      torch.stack([-sy, zero, cy], -1)], -2)
    Rz = torch.stack([torch.stack([cz, -sz, zero], -1),
                      torch.stack([sz, cz, zero], -1),
                      torch.stack([zero, zero, one], -1)], -2)
    R = Rz @ Ry @ Rx
    t = torch.stack([tx, ty, tz], -1).unsqueeze(-1)
    mat = torch.zeros(B, 4, 4, device=pose6.device)
    mat[:, :3, :3] = R
    mat[:, :3, 3:4] = t
    mat[:, 3, 3] = 1.0
    return mat


def inverse_warp(I_src, disp_tgt, pose, K, min_depth=0.1, max_depth=100.0):
    B, _, H, W = disp_tgt.shape
    device = disp_tgt.device
    disp = disp_tgt.clamp(min=1e-3)
    depth = (1.0 / disp).clamp(min_depth, max_depth)
    y, x = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=device),
        torch.arange(W, dtype=torch.float32, device=device),
        indexing="ij",
    )
    pix = torch.stack([x, y, torch.ones_like(x)], dim=0)
    pix = pix.unsqueeze(0).expand(B, -1, -1, -1).reshape(B, 3, -1)
    K_inv = torch.inverse(K).unsqueeze(0)
    cam_tgt = depth.reshape(B, 1, -1) * (K_inv @ pix)
    pose_mat = pose_to_mat(pose)
    cam_tgt_h = torch.cat([cam_tgt, torch.ones_like(cam_tgt[:, :1])], dim=1)
    cam_src = (pose_mat @ cam_tgt_h)[:, :3]
    K_b = K.unsqueeze(0).expand(B, -1, -1)
    pix_src = K_b @ cam_src
    z_src = pix_src[:, 2:3]
    pix_x = pix_src[:, 0:1] / z_src.clamp(min=1e-3)
    pix_y = pix_src[:, 1:2] / z_src.clamp(min=1e-3)
    grid_x = 2.0 * pix_x / (W - 1) - 1.0
    grid_y = 2.0 * pix_y / (H - 1) - 1.0
    grid = torch.cat([grid_x, grid_y], dim=1).reshape(B, 2, H, W).permute(0, 2, 3, 1)
    warped = F.grid_sample(I_src, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    valid = ((pix_x.reshape(B, H, W) >= 0) & (pix_x.reshape(B, H, W) < W)
             & (pix_y.reshape(B, H, W) >= 0) & (pix_y.reshape(B, H, W) < H)
             & (z_src.reshape(B, H, W) > 1e-3)).float().unsqueeze(1)
    return warped, valid


def photometric_metric(warped, target, valid):
    l1 = (warped - target).abs().mean(dim=1, keepdim=True)
    if valid is not None:
        l1 = l1 * valid
        return (l1.sum() / (valid.sum() + 1e-6)).item()
    return l1.mean().item()


# ===========================================================================
# Visualization
# ===========================================================================
def depth_to_color(depth):
    """深度 → RGB 伪彩色。用 percentile 归一化，无效区域画黑。"""
    d = depth.astype(np.float32)
    finite = np.isfinite(d) & (d > 1e-6)
    if finite.sum() < 10:
        return np.zeros((*d.shape, 3), dtype=np.uint8)

    lo = np.percentile(d[finite], 5)
    hi = np.percentile(d[finite], 95)
    dn = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1)

    # 近处红、远处蓝（反转 colormap）
    r = np.clip(1.0 - 3.0 * dn, 0, 1)
    g = np.clip(1.5 - np.abs(3.0 * dn - 1.5), 0, 1)
    b = np.clip(3.0 * dn - 2.0, 0, 1)

    rgb = np.stack([r, g, b], axis=-1)
    rgb[~finite] = 0
    return (rgb * 255).astype(np.uint8)


def tensor_to_np(t):
    t = t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (t * 255).astype(np.uint8)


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
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--save-vis", type=str, default="")
    parser.add_argument("--vis-n", type=int, default=10)
    parser.add_argument("--vis-full", action="store_true",
                        help="可视化时把深度图 resize 回原始尺寸，再和原图拼接")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")

    root = Path(args.root)
    split_dir = root / args.split
    video_ids = sorted([p.name for p in split_dir.iterdir() if p.is_dir()])
    print(f"{args.split} videos: {len(video_ids)}")

    dataset = UVMultiEvalDataset(
        root, args.split, video_ids,
        crop_size=tuple(args.crop_size),
        frame_gap=args.frame_gap,
        sample_stride=args.sample_stride,
    )
    print(f"Samples: {len(dataset)}")
    print(f"Videos with depth: {dataset.n_with_depth} / {len(video_ids)}")

    if args.max_samples > 0:
        dataset.samples = dataset.samples[:args.max_samples]
        print(f"Limited to {len(dataset)} samples")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    encoder = ResNetEncoder(pretrained=False)
    decoder = DepthDecoder(encoder.num_ch)
    depth_net = nn.Module()
    depth_net.encoder = encoder
    depth_net.decoder = decoder
    depth_net.to(device)
    pose_net = PoseDecoder().to(device)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    if "depth" not in ckpt or "pose" not in ckpt:
        raise SystemExit(
            f"[legacy] {args.ckpt} 不含 'depth'/'pose' 键，说明它是当前有监督仓库的 "
            f"checkpoint。本脚本是旧自监督分支，无法加载；"
            f"请改用 eval_ckpt.py 或 eval_multi_scene.py。")
    depth_net.load_state_dict(ckpt["depth"])
    pose_net.load_state_dict(ckpt["pose"])
    depth_net.eval()
    pose_net.eval()
    print(f"Loaded: {args.ckpt} (epoch={ckpt.get('epoch')})")

    H, W = args.crop_size
    FOV_H = 96.0
    ORIG_W, ORIG_H = 1280, 720
    f_orig = (ORIG_W / 2.0) / math.tan(math.radians(FOV_H / 2.0))
    fx = f_orig * (W / ORIG_W)
    fy = f_orig * (H / ORIG_H)
    K = torch.tensor([
        [fx, 0, W / 2.0],
        [0, fy, H / 2.0],
        [0, 0, 1.0],
    ], dtype=torch.float32, device=device)

    vis_dir = None
    if args.save_vis:
        vis_dir = Path(args.save_vis)
        vis_dir.mkdir(parents=True, exist_ok=True)

    photo_acc = 0.0
    n_photo = 0
    n_vis = 0

    # 深度分布统计
    depth_min_all, depth_max_all, depth_mean_all = [], [], []

    with torch.no_grad():
        for batch_idx, (I_t, I_t1, d_gt, valid) in enumerate(loader):
            I_t = I_t.to(device)
            I_t1 = I_t1.to(device)

            disp = depth_net.decoder(depth_net.encoder(I_t))
            depth_pred = (1.0 / disp.clamp(min=1e-3)).clamp(0.1, 100.0)

            # 深度分布
            depth_min_all.append(depth_pred.min().item())
            depth_max_all.append(depth_pred.max().item())
            depth_mean_all.append(depth_pred.mean().item())

            # 光度
            pose = pose_net(I_t, I_t1)
            warped, warp_valid = inverse_warp(I_t1, disp, pose, K)
            photo = photometric_metric(warped, I_t, warp_valid)
            photo_acc += photo
            n_photo += 1

            # 可视化
            if vis_dir is not None and n_vis < args.vis_n:
                B = I_t.shape[0]
                for b in range(B):
                    if n_vis >= args.vis_n:
                        break

                    rgb = tensor_to_np(I_t[b])
                    dep = depth_pred[b, 0].cpu().numpy()

                    if args.vis_full:
                        # 把深度 resize 回原始尺寸（假设原图是 1280x720，按你的数据调整）
                        orig_w, orig_h = 1280, 720
                        dep_resized = np.asarray(
                            Image.fromarray(dep.astype(np.float32)).resize(
                                (orig_w, orig_h), Image.BILINEAR),
                            dtype=np.float32,
                        )
                        rgb_full = np.asarray(
                            Image.fromarray(rgb).resize((orig_w, orig_h), Image.BILINEAR),
                            dtype=np.uint8,
                        )
                        dep_color = depth_to_color(dep_resized)
                        combined = np.concatenate([rgb_full, dep_color], axis=1)
                    else:
                        dep_color = depth_to_color(dep)
                        combined = np.concatenate([rgb, dep_color], axis=1)

                    Image.fromarray(combined).save(vis_dir / f"{batch_idx:04d}_{b:02d}.png")
                    n_vis += 1

            if (batch_idx + 1) % 20 == 0:
                print(f"  processed {batch_idx + 1} batches", flush=True)

    print()
    print("=" * 70)
    print(f"EVAL on {args.split}")
    print("=" * 70)
    print(f"Samples evaluated: {n_photo}")
    print(f"Warp L1          : {photo_acc / n_photo:.4f}")

    if depth_min_all:
        print()
        print("Depth prediction stats (per batch min/max/mean):")
        print(f"  min  : {np.mean(depth_min_all):.3f}")
        print(f"  max  : {np.mean(depth_max_all):.3f}")
        print(f"  mean : {np.mean(depth_mean_all):.3f}")

    if vis_dir is not None:
        print(f"Visualizations: {n_vis} -> {vis_dir}")


if __name__ == "__main__":
    main()