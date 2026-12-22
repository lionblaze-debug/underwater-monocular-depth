from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ConvBlockGN(nn.Module):
    def __init__(self, in_ch, out_ch, num_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


def _make_convblock(in_ch, out_ch, norm):
    if norm == "gn":
        return ConvBlockGN(in_ch, out_ch)
    return ConvBlock(in_ch, out_ch)


class DepthHead(nn.Module):
    """
    P10：多尺度深度监督。
    forward 返回 dict: {'d3': /8, 'd2': /4, 'd1': /2, 'd0': /1}
    每个尺度独立 1x1 conv 输出深度，训练时对 4 个尺度都算 loss。
    推理时只取 'd0'。
    """

    def __init__(self, chs, out_channels=1, d_min=0.3, d_max=13.0, norm="gn"):
        super().__init__()
        self.register_buffer("log_min", torch.tensor(math.log(d_min)))
        self.register_buffer("log_max", torch.tensor(math.log(d_max)))
        self.d_min, self.d_max = d_min, d_max

        c1, c2, c3, c4 = chs

        # 上采样保持 ConvTranspose2d（P9 已证明 bilinear 更差）
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = _make_convblock(c3 + c3, c3, norm)

        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = _make_convblock(c2 + c2, c2, norm)

        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = _make_convblock(c1 + c1, c1, norm)

        self.up0 = nn.ConvTranspose2d(c1, c1 // 2, 2, stride=2)
        self.dec0 = _make_convblock(c1 // 2, c1 // 2, norm)

        # 4 个尺度各一个输出头（P10 新增）
        self.out_d3 = nn.Conv2d(c3, out_channels, 1)
        self.out_d2 = nn.Conv2d(c2, out_channels, 1)
        self.out_d1 = nn.Conv2d(c1, out_channels, 1)
        self.out    = nn.Conv2d(c1 // 2, out_channels, 1)

    def _to_depth(self, raw):
        log_d = torch.sigmoid(raw) * (self.log_max - self.log_min) + self.log_min
        return torch.exp(log_d)

    def forward(self, feats, target_size):
        e1, e2, e3, e4 = feats[0], feats[1], feats[2], feats[3]

        d3 = self.up3(e4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d3_raw = self.out_d3(d3)                          # /8

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d2_raw = self.out_d2(d2)                          # /4

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        d1_raw = self.out_d1(d1)                          # /2

        d0 = self.up0(d1)
        d0 = self.dec0(d0)
        d0 = F.interpolate(d0, size=target_size,
                           mode="bilinear", align_corners=False)
        d0_raw = self.out(d0)                             # /1

        return {
            "d3": self._to_depth(d3_raw),
            "d2": self._to_depth(d2_raw),
            "d1": self._to_depth(d1_raw),
            "d0": self._to_depth(d0_raw),
            "d0_raw_size": d0_raw.shape[-2:],  # 给 loss 做插值用
        }


class ResNetDepth(nn.Module):
    def __init__(self, pretrained=True, out_channels=1,
                 d_min=0.3, d_max=13.0, norm="gn"):
        super().__init__()
        lw = "/root/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
        if pretrained and Path(lw).exists():
            # pretrained=True 才会真正加载；file 覆盖让 timm 直接读本地权重
            self.backbone = timm.create_model(
                'resnet18', pretrained=True, features_only=True,
                out_indices=(1, 2, 3, 4), pretrained_cfg_overlay=dict(file=lw))
            print(f"[ResNetDepth] loaded local weights {lw}")
        else:
            self.backbone = timm.create_model(
                'resnet18', pretrained=pretrained, features_only=True,
                out_indices=(1, 2, 3, 4))
            print("[ResNetDepth] timm default")
        chs = self.backbone.feature_info.channels()
        print(f"[ResNetDepth] chs={chs}, d=[{d_min},{d_max}], norm={norm}")
        self.head = DepthHead(chs, out_channels, d_min, d_max, norm)

    def forward(self, x):
        return self.head(self.backbone(x), x.shape[-2:])


class ConvNeXtDepth(nn.Module):
    def __init__(self, pretrained=True, out_channels=1,
                 d_min=0.3, d_max=13.0, norm="gn"):
        super().__init__()
        self.backbone = timm.create_model(
            'convnext_tiny', pretrained=pretrained, features_only=True,
            out_indices=(0, 1, 2, 3))
        chs = self.backbone.feature_info.channels()
        self.head = DepthHead(chs, out_channels, d_min, d_max, norm)

    def forward(self, x):
        return self.head(self.backbone(x), x.shape[-2:])


class MambaOutDepth(nn.Module):
    def __init__(self, pretrained=True, out_channels=1,
                 d_min=0.3, d_max=13.0, norm="gn"):
        super().__init__()
        self.backbone = timm.create_model(
            'mambaout_tiny', pretrained=pretrained, features_only=True,
            out_indices=(0, 1, 2, 3), output_fmt='NCHW')
        chs = self.backbone.feature_info.channels()
        self.head = DepthHead(chs, out_channels, d_min, d_max, norm)

    def forward(self, x):
        return self.head(self.backbone(x), x.shape[-2:])


def build_depth_model(backbone="resnet18", pretrained=True,
                      d_min=0.3, d_max=13.0, norm="gn"):
    if backbone == "convnext_tiny":
        return ConvNeXtDepth(pretrained, 1, d_min, d_max, norm)
    if backbone == "resnet18":
        return ResNetDepth(pretrained, 1, d_min, d_max, norm)
    if backbone == "mambaout_t":
        return MambaOutDepth(pretrained, 1, d_min, d_max, norm)
    raise ValueError(f"unknown backbone: {backbone}")


# ===========================================================================
# 辅助：推理时只取 d0（兼容 viz/eval 脚本）
# ===========================================================================
def get_final_depth(model_output):
    """model(x) 返回 dict；此函数返回 d0（/1 尺度）。"""
    if isinstance(model_output, dict):
        return model_output["d0"]
    return model_output