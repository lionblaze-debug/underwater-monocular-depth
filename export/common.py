"""ONNX / TensorRT 导出与基准脚本共用的工具。

放在 export/ 下，脚本统一以 `python export/xxx.py` 运行；内部把仓库根目录
插入 sys.path，因此可以直接 import model_depth / eval_ckpt。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval_ckpt import EvalDataset, load_scene_pairs, split_pairs  # noqa: E402
from model_depth import build_depth_model  # noqa: E402


class DepthOnly(nn.Module):
    """把 model(x) 的 dict 输出收成单个 d0 tensor，ONNX 只暴露一个输出。"""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)["d0"]


def load_ckpt_model(ckpt_path, use="ema", device="cpu"):
    """加载 checkpoint 中的指定权重（默认 EMA），返回 (DepthOnly, ckpt_args)。"""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    if use == "ema" and ck.get("ema"):
        sd = ck["ema"]
    elif use == "swa" and ck.get("swa_model"):
        sd = ck["swa_model"]
    else:
        sd = ck["model"]

    model = build_depth_model(
        a["backbone"], pretrained=False,
        d_min=a["depth_min"], d_max=a["depth_max"],
        norm=a.get("norm", "gn"))
    model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    print(f"[common] ckpt={ckpt_path} use={use} epoch={ck.get('epoch')} "
          f"d=[{a['depth_min']},{a['depth_max']}] norm={a.get('norm')}")
    return DepthOnly(model).to(device).eval(), a


def load_eval_frames(root, scenes, crop_size, n_frames, depth_min, depth_max):
    """
    取 n_frames 个真实帧（跨场景均匀抽样，按 uniform 切分取帧，再等间隔降采样）。
    返回 list[(rgb[1,3,h,w], gt[1,1,h,w], valid[1,1,h,w], tag)]
    """
    crop_h, crop_w = crop_size
    pairs = []
    for scene in scenes:
        all_p = load_scene_pairs(Path(root), scene)
        scene_pairs = split_pairs(all_p, "uniform")
        pairs.extend((p, scene) for p in scene_pairs)

    if len(pairs) > n_frames:
        step = len(pairs) / float(n_frames)
        pairs = [pairs[int(i * step)] for i in range(n_frames)]

    ds = EvalDataset([p for p, _ in pairs], crop_size, depth_min, depth_max)
    frames = []
    for (_, scene), i in zip(pairs, range(len(pairs))):
        rgb, gt, valid, stem = ds[i]
        if (rgb.shape[-2], rgb.shape[-1]) != (crop_h, crop_w):
            # 真实帧比请求尺寸小：replicate 补边（与 eval_holdout 的 pad720 同思路）
            pad_h = max(0, crop_h - rgb.shape[-2])
            pad_w = max(0, crop_w - rgb.shape[-1])
            if pad_h or pad_w:
                rgb = F.pad(rgb, (0, pad_w, 0, pad_h), mode="replicate")
                gt = F.pad(gt, (0, pad_w, 0, pad_h), mode="replicate")
                valid = F.pad(valid, (0, pad_w, 0, pad_h), mode="replicate")
        frames.append((rgb.unsqueeze(0), gt.unsqueeze(0), valid.unsqueeze(0),
                       f"{scene}/{stem}"))
    print(f"[common] frames={len(frames)} crop={crop_size} scenes={scenes}")
    return frames


def pad_or_crop_to(rgb, height, width):
    """把输入整理成 (1,3,height,width)：大了中心裁剪，小了 replicate 补边。"""
    h, w = rgb.shape[-2:]
    if h > height or w > width:
        top, left = (h - height) // 2, (w - width) // 2
        return rgb[..., top:top + height, left:left + width]
    if h < height or w < width:
        return F.pad(rgb, (0, width - w, 0, height - h), mode="replicate")
    return rgb


def depth_metrics(pred, gt, valid, depth_min=0.3, depth_max=13.0):
    """与 eval_ckpt.evaluate 同口径的逐像素指标（单帧）。"""
    m = (valid > 0).bool() & (gt > depth_min) & (gt < depth_max)
    if m.sum() < 100:
        return None
    p = pred[m].clamp(min=1e-3)
    g = gt[m].clamp(min=1e-3)
    th = torch.max(p / g, g / p)
    return {
        "abs_rel": ((p - g).abs() / g).mean().item(),
        "rmse": torch.sqrt(((p - g) ** 2).mean()).item(),
        "delta1": (th < 1.25).float().mean().item(),
        "n_px": int(m.sum().item()),
    }


def pair_diff(a, b, valid=None):
    """两个预测张量之间的差异：最大绝对误差、平均相对误差。"""
    if valid is not None and valid.sum() > 0:
        m = valid > 0
        a = a[m]
        b = b[m]
    d = (a - b).abs()
    rel = d / b.clamp(min=1e-3)
    return {
        "max_abs": d.max().item(),
        "mean_abs": d.mean().item(),
        "mean_rel": rel.mean().item(),
    }
