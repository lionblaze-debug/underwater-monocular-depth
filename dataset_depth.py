from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    import tifffile
    HAS_TIFFFILE = True
except ImportError:
    HAS_TIFFFILE = False
    from PIL import Image


def load_tiff(path):
    if HAS_TIFFFILE:
        return tifffile.imread(str(path))
    return np.asarray(Image.open(path))


def load_rgb_tiff(path):
    arr = load_tiff(path)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[0] in (3, 4):
        arr = arr.transpose(1, 2, 0)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    elif arr.dtype == np.uint16:
        arr = arr.astype(np.float32) / 65535.0
    else:
        arr = arr.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / (arr.max() + 1e-6)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_depth_tiff(path):
    arr = load_tiff(path).astype(np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, None)
    return torch.from_numpy(arr).unsqueeze(0)


def compute_rgb_stats(pairs, num_samples=50):
    means, stds = [], []
    for img_path, _ in pairs[:num_samples]:
        rgb = load_rgb_tiff(img_path)
        means.append(rgb.mean(dim=(1, 2)))
        stds.append(rgb.std(dim=(1, 2)))
    return torch.stack(means).mean(0), torch.stack(stds).mean(0)


class FLSeaDepthDataset(Dataset):
    """
    val_mode:
      - 'tail'    : 末 20% 帧
      - 'uniform' : 每 val_stride 帧抽 1 帧
      - 'block'   : 每 block_size 帧一段，抽 20% 的段

    scene_balance:
      仅在 split='train' 且多场景时生效。

    color_norm:
      True 时把各场景 RGB 归一化到 color_norm_target 的统计分布。
      若当前 scenes 不包含 target，会自动补算 target 的统计。
      单场景 dataset 且 scene==target 时，归一化是 no-op。
    """

    def __init__(self, root, scenes=None, split="train",
                 crop_size=(320, 640), val_ratio=0.2,
                 val_mode="uniform", val_stride=5,
                 block_size=30, block_seed=42,
                 scene_balance=False,
                 color_norm=False, color_norm_target="rock_garden1",
                 depth_min=0.3, depth_max=9.5, strong_aug=False):
        if scenes is None:
            scenes = ["rock_garden1"]
        if isinstance(scenes, str):
            scenes = [scenes]

        self.crop_h, self.crop_w = crop_size
        self.training = (split == "train")
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.strong_aug = strong_aug and self.training
        self.val_mode = val_mode
        self.val_stride = val_stride
        self.block_size = block_size
        self.block_seed = block_seed
        self.val_ratio = val_ratio
        self.color_norm = color_norm
        self.color_norm_target = color_norm_target
        self.scene_stats = {}
        self.color_norm_enabled = False
        self.norm_target_mean = None
        self.norm_target_std = None

        per_scene = []
        scene_of_pair = []
        for scene in scenes:
            pairs = self._load_scene_pairs(Path(root), scene)
            chosen = self._split_pairs(pairs, split)
            per_scene.append(chosen)
            scene_of_pair.extend([scene] * len(chosen))
            print(f"[{scene}/{split}] pairs: {len(chosen)} "
                  f"(total {len(pairs)}, mode={val_mode})")

        if scene_balance and split == "train" and len(per_scene) > 1:
            max_n = max(len(p) for p in per_scene)
            balanced, balanced_scenes = [], []
            for scene, p in zip(scenes, per_scene):
                repeat = max(1, round(max_n / max(1, len(p))))
                balanced.extend(p * repeat)
                balanced_scenes.extend([scene] * (len(p) * repeat))
                print(f"  [balance] {scene}: {len(p)} -> {len(p) * repeat}")
            all_pairs = balanced
            scene_of_pair = balanced_scenes
        else:
            all_pairs = [x for p in per_scene for x in p]

        self.pairs = all_pairs
        self.scene_of_pair = scene_of_pair

        # ===== 颜色归一化：无论单场景还是多场景，都计算 stats =====
        if color_norm:
            scenes_to_stat = list(scenes)
            if color_norm_target not in scenes_to_stat:
                scenes_to_stat.append(color_norm_target)
            for scene in scenes_to_stat:
                try:
                    sp = self._load_scene_pairs(Path(root), scene)
                    m, s = compute_rgb_stats(sp, num_samples=100)
                    self.scene_stats[scene] = {"mean": m, "std": s}
                    print(f"[color_norm] {scene}: mean={m.tolist()}, "
                          f"std={s.tolist()}")
                except FileNotFoundError:
                    print(f"[color_norm] WARNING: {scene} 不存在，跳过")
            if color_norm_target in self.scene_stats:
                self.norm_target_mean = self.scene_stats[color_norm_target]["mean"]
                self.norm_target_std = self.scene_stats[color_norm_target]["std"]
                self.color_norm_enabled = True
                print(f"[color_norm] target={color_norm_target} 生效")
            else:
                print(f"[color_norm] WARNING: target={color_norm_target} 不存在，"
                      f"颜色归一化关闭")

        print(f"[combined/{split}] total: {len(self.pairs)}, "
              f"d=[{depth_min},{depth_max}], scenes={scenes}, "
              f"balance={scene_balance and split == 'train'}, "
              f"color_norm={self.color_norm_enabled}")

    @staticmethod
    def _load_scene_pairs(root, scene):
        img_dir = root / scene / "imgs" / "LFT"
        depth_dir = root / scene / "depth" / "LFT"
        if not img_dir.exists() or not depth_dir.exists():
            raise FileNotFoundError(f"missing: {img_dir} or {depth_dir}")
        depth_files = {p.stem: p for p in sorted(depth_dir.glob("*.tif"))}
        pairs = []
        for img_path in sorted(img_dir.glob("*.tif")):
            stem = f"{img_path.stem}_abs_depth"
            if stem in depth_files:
                pairs.append((img_path, depth_files[stem]))
        if not pairs:
            raise RuntimeError(f"No pairs in {scene}")
        return sorted(pairs, key=lambda x: x[0].stem)

    def _split_pairs(self, pairs, split):
        n = len(pairs)
        mode = self.val_mode
        if mode == "tail":
            n_val = max(1, int(n * self.val_ratio))
            return pairs[:-n_val] if split == "train" else pairs[-n_val:]
        if mode == "uniform":
            val_idx = set(range(0, n, self.val_stride))
            return [p for i, p in enumerate(pairs)
                    if (i in val_idx) == (split == "val")]
        if mode == "block":
            rng = random.Random(self.block_seed)
            n_blocks = (n + self.block_size - 1) // self.block_size
            n_val_blocks = max(1, int(n_blocks * self.val_ratio))
            val_blocks = set(rng.sample(range(n_blocks), n_val_blocks))
            return [p for i, p in enumerate(pairs)
                    if (i // self.block_size in val_blocks) == (split == "val")]
        raise ValueError(mode)

    def __len__(self):
        return len(self.pairs)

    def _apply_color_norm(self, rgb, scene):
        if not self.color_norm_enabled or scene == self.color_norm_target:
            return rgb
        if scene not in self.scene_stats:
            return rgb  # 防御：未知场景直接跳过
        s = self.scene_stats[scene]
        rgb = (rgb - s["mean"].view(3, 1, 1)) / \
              s["std"].view(3, 1, 1).clamp_min(1e-6) * \
              self.norm_target_std.view(3, 1, 1) + \
              self.norm_target_mean.view(3, 1, 1)
        return rgb.clamp(0.0, 1.0)

    def __getitem__(self, idx):
        img_path, depth_path = self.pairs[idx]
        scene = self.scene_of_pair[idx]

        rgb = load_rgb_tiff(img_path)
        rgb = self._apply_color_norm(rgb, scene)

        depth = load_depth_tiff(depth_path)
        if rgb.shape[-2:] != depth.shape[-2:]:
            depth = F.interpolate(depth.unsqueeze(0), size=rgb.shape[-2:],
                                  mode="nearest").squeeze(0)
        H, W = rgb.shape[-2:]
        ch, cw = min(self.crop_h, H), min(self.crop_w, W)
        if self.training:
            top = random.randint(0, H - ch)
            left = random.randint(0, W - cw)
        else:
            top, left = (H - ch) // 2, (W - cw) // 2
        rgb = rgb[:, top:top + ch, left:left + cw]
        depth = depth[:, top:top + ch, left:left + cw]
        if self.training and random.random() < 0.5:
            rgb = rgb.flip(-1)
            depth = depth.flip(-1)
        valid = ((depth > self.depth_min) & (depth < self.depth_max)).float()
        depth = depth.clamp(self.depth_min, self.depth_max) * valid
        return rgb, depth, valid, img_path.stem


def get_depth_loader(root, scenes, split, crop_size=(320, 640),
                     batch_size=4, workers=4, depth_min=0.3, depth_max=9.5,
                     strong_aug=False, val_mode="uniform", val_stride=5,
                     block_size=30, block_seed=42, scene_balance=False,
                     color_norm=False, color_norm_target="rock_garden1"):
    ds = FLSeaDepthDataset(
        root=root, scenes=scenes, split=split, crop_size=crop_size,
        val_mode=val_mode, val_stride=val_stride,
        block_size=block_size, block_seed=block_seed,
        scene_balance=scene_balance,
        color_norm=color_norm, color_norm_target=color_norm_target,
        depth_min=depth_min, depth_max=depth_max, strong_aug=strong_aug)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                        num_workers=workers, pin_memory=True,
                        drop_last=(split == "train"))
    return ds, loader