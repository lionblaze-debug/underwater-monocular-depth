import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset_depth import FLSeaDepthDataset
from model_depth import build_depth_model
from train_depth import eval_epoch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--root", type=str, default="/root/autodl-tmp/FLSea")
    p.add_argument("--scenes", type=str, nargs="+",
                   default=["rock_garden1", "rock_garden2"])
    p.add_argument("--use", type=str, default="auto",
                   choices=["auto", "model", "ema", "swa"])
    p.add_argument("--color-norm", action="store_true")
    p.add_argument("--color-norm-target", type=str, default="rock_garden1")
    p.add_argument("--val-mode", type=str, default="uniform")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]

    model = build_depth_model(
        a["backbone"], pretrained=False,
        d_min=a["depth_min"], d_max=a["depth_max"],
        norm=a.get("norm", "gn"),
    ).to(device)

    if args.use == "swa" or (args.use == "auto" and ck.get("epoch") == "swa"):
        sd = ck["model"]
        tag = "swa"
    elif args.use == "ema" or (args.use == "auto" and ck.get("ema")
                              and a.get("use_ema")):
        sd = ck["ema"]
        tag = "ema"
    else:
        sd = ck["model"]
        tag = "model"

    model.load_state_dict(sd)
    model.eval()
    print(f"ckpt: {args.ckpt}  use={tag}  epoch={ck.get('epoch')}")
    print(f"color_norm={args.color_norm}, target={args.color_norm_target}")
    print()

    results = {}
    for scene in args.scenes:
        ds = FLSeaDepthDataset(
            root=Path(args.root), scenes=[scene], split="val",
            crop_size=tuple(a["crop_size"]),
            val_mode=args.val_mode,
            color_norm=args.color_norm,
            color_norm_target=args.color_norm_target,
            depth_min=a["depth_min"], depth_max=a["depth_max"],
        )
        loader = DataLoader(ds, batch_size=4, shuffle=False,
                            num_workers=2, pin_memory=True)
        _, m = eval_epoch(model, loader, device)
        results[scene] = m
        print(f"[{scene}] n={len(ds):4d} | "
              f"AbsRel={m['abs_rel']:.4f} RMSE={m['rmse']:.4f} "
              f"δ1={m['d1']:.4f} δ2={m['d2']:.4f} δ3={m['d3']:.4f}")

    print("\n=== 汇总 ===")
    for scene, m in results.items():
        print(f"  {scene:>20s}: AbsRel={m['abs_rel']:.4f}  δ1={m['d1']:.4f}")


if __name__ == "__main__":
    main()