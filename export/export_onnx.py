"""把训练好的深度模型导出成固定分辨率的 ONNX，并用 ONNX Runtime 校验数值等价。

用法（仓库根目录执行）：

    python export/export_onnx.py \
        --ckpt weights/ckpt_P10_2_ms_unfreeze_best.pt --use ema \
        --height 320 --width 640 --opset 17

    # 顺手在真实帧上校验（给了 --root 才做）
    python export/export_onnx.py --ckpt weights/ckpt_P10_2_ms_unfreeze_best.pt \
        --root /path/to/FLSea --scenes canyon1 rock_garden2 --n-frames 8

注意：

- 输入尺寸必须被 32 整除（解码器 4 次 stride-2 上采样 + 输入 3 次下采样），
  720×1280 不满足，请按需要单独导出（例如 pad720 口径用 736×1280）。
- 只把 batch 维设为动态；空间维写死，避免 GroupNorm 在不同视野下统计量漂移
  （README「口径与局限」里实测 320×640→448×896→704×1280 AbsRel 0.049→0.073→0.132）。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from common import (REPO, depth_metrics, load_ckpt_model, load_eval_frames,
                    pair_diff, pad_or_crop_to)


def export_onnx(wrapper, height, width, out_path, opset):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, height, width)
    kwargs = dict(
        input_names=["rgb"], output_names=["depth"],
        dynamic_axes={"rgb": {0: "batch"}, "depth": {0: "batch"}},
        opset_version=opset, do_constant_folding=True,
    )
    # torch>=2.5 默认 dynamo=True，这里固定用传统 TorchScript 导出，跨版本一致
    try:
        torch.onnx.export(wrapper, dummy, str(out_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(out_path), **kwargs)
    return out_path


def make_session(onnx_path, threads):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(onnx_path), opts,
                                providers=["CPUExecutionProvider"])


def check_random(wrapper, sess, height, width, opset_meta):
    x = torch.randn(2, 3, height, width)
    with torch.no_grad():
        ref = wrapper(x)
    got = torch.from_numpy(sess.run(None, {"rgb": x.numpy()})[0])
    d = pair_diff(got, ref)
    print(f"[verify-random] max_abs={d['max_abs']:.3e} "
          f"mean_abs={d['mean_abs']:.3e} mean_rel={d['mean_rel']:.3e}")
    return {"random": {"max_abs": d["max_abs"], "mean_abs": d["mean_abs"],
                       "mean_rel": d["mean_rel"], **opset_meta}}


def check_frames(wrapper, sess, frames, batch_size, depth_min, depth_max):
    """真实帧上对比 torch 与 onnxruntime 的输出和指标。"""
    rows = []
    worst = {"max_abs": 0.0, "mean_rel": 0.0, "tag": None}
    for start in range(0, len(frames), batch_size):
        chunk = frames[start:start + batch_size]
        x = torch.cat([f[0] for f in chunk], dim=0)
        gt = torch.cat([f[1] for f in chunk], dim=0)
        valid = torch.cat([f[2] for f in chunk], dim=0)
        with torch.no_grad():
            ref = wrapper(x)
        got = torch.from_numpy(sess.run(None, {"rgb": x.numpy()})[0])
        d = pair_diff(got, ref, valid)
        for i, f in enumerate(chunk):
            mt = depth_metrics(ref[i], gt[i], valid[i], depth_min, depth_max)
            mo = depth_metrics(got[i], gt[i], valid[i], depth_min, depth_max)
            rows.append({
                "frame": f[3],
                "max_abs": (got[i] - ref[i]).abs().max().item(),
                "torch_abs_rel": None if mt is None else mt["abs_rel"],
                "ort_abs_rel": None if mo is None else mo["abs_rel"],
            })
            if d["max_abs"] > worst["max_abs"]:
                worst = {"max_abs": d["max_abs"], "mean_rel": d["mean_rel"],
                         "tag": f[3]}
        print(f"[verify-frames] {chunk[0][3]}..{chunk[-1][3]} "
              f"max_abs={d['max_abs']:.3e} mean_rel={d['mean_rel']:.3e}")

    valid_rows = [r for r in rows if r["torch_abs_rel"] is not None]
    if valid_rows:
        n = len(valid_rows)
        t_abs = sum(r["torch_abs_rel"] for r in valid_rows) / n
        o_abs = sum(r["ort_abs_rel"] for r in valid_rows) / n
        print(f"[verify-frames] AbsRel(torch)={t_abs:.5f} "
              f"AbsRel(ort)={o_abs:.5f} Δ={o_abs - t_abs:+.6f} (n={n})")
    else:
        t_abs = o_abs = None
        print("[verify-frames] 所有帧有效像素不足 100，跳过指标对比")

    print(f"[verify-frames] 全帧最大绝对误差 {worst['max_abs']:.3e} "
          f"@ {worst['tag']}")
    return {"frames": rows, "torch_abs_rel_mean": t_abs,
            "ort_abs_rel_mean": o_abs, "worst": worst}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str,
                   default=str(REPO / "weights/ckpt_P10_2_ms_unfreeze_best.pt"))
    p.add_argument("--use", type=str, default="ema",
                   choices=["model", "ema", "swa"])
    p.add_argument("--height", type=int, default=320)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--out", type=str, default=None,
                   help="默认 export/onnx/depth_<H>x<W>.onnx")
    p.add_argument("--report", type=str, default=None,
                   help="默认与 onnx 同名的 .check.json")
    p.add_argument("--root", type=str, default=None,
                   help="FLSea 根目录；给了就做真实帧数值校验")
    p.add_argument("--scenes", type=str, nargs="+",
                   default=["canyon1", "rock_garden2"])
    p.add_argument("--n-frames", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    assert args.height % 32 == 0 and args.width % 32 == 0, \
        f"输入尺寸必须能被 32 整除，收到 {args.height}x{args.width}"
    out_path = Path(args.out) if args.out else \
        REPO / "export" / "onnx" / f"depth_{args.height}x{args.width}.onnx"
    report_path = Path(args.report) if args.report else \
        out_path.with_suffix(".check.json")

    wrapper, ckpt_args = load_ckpt_model(args.ckpt, args.use, args.device)

    t0 = time.time()
    export_onnx(wrapper, args.height, args.width, out_path, args.opset)
    export_s = time.time() - t0
    size_mb = out_path.stat().st_size / 2 ** 20
    print(f"[export] {out_path} ({size_mb:.1f} MiB, {export_s:.1f}s, "
          f"opset={args.opset})")

    sess = make_session(out_path, args.threads)
    inp = sess.get_inputs()[0]
    print(f"[onnx] input={inp.name} {inp.shape} dtype={inp.type} | "
          f"output={sess.get_outputs()[0].name} "
          f"{sess.get_outputs()[0].shape}")

    report = {
        "ckpt": str(args.ckpt),
        "use": args.use,
        "onnx": str(out_path.relative_to(REPO)) if out_path.is_relative_to(REPO)
        else str(out_path),
        "height": args.height, "width": args.width, "opset": args.opset,
        "export_seconds": round(export_s, 2),
        "size_mib": round(size_mb, 1),
        "ckpt_args": {k: ckpt_args[k] for k in
                      ("backbone", "norm", "depth_min", "depth_max")},
    }
    meta = {"opset": args.opset, "size_mib": round(size_mb, 1)}
    report.update(check_random(wrapper, sess, args.height, args.width, meta))

    if args.root:
        frames = load_eval_frames(args.root, args.scenes,
                                  (args.height, args.width), args.n_frames,
                                  ckpt_args["depth_min"], ckpt_args["depth_max"])
        frames = [(pad_or_crop_to(r, args.height, args.width), g, v, t)
                  for r, g, v, t in frames]
        report.update({"frames_check": check_frames(
            wrapper, sess, frames, args.batch_size,
            ckpt_args["depth_min"], ckpt_args["depth_max"])})

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(f"[export] report -> {report_path}")


if __name__ == "__main__":
    main()
