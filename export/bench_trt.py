"""对比 PyTorch 与 TensorRT 引擎：延迟（batch=1/4）、显存、真实帧精度。

    python export/bench_trt.py --name depth_320x640 \
        --onnx export/onnx/depth_320x640.onnx \
        --root /path/to/FLSea --scenes canyon1 rock_garden2 canyon2 \
        --n-frames 24 --batches 1 4

需要 GPU + 已构建好的 `export/trt/<name>_fp32.engine` / `_fp16.engine`。
延迟口径：预热后逐次打 CUDA event，取中位数（另给 p10/p90），不含前后处理。
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from pathlib import Path

import torch

from common import (REPO, depth_metrics, load_ckpt_model, load_eval_frames,
                    pair_diff, pad_or_crop_to)


def gpu_name():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, check=False).stdout.strip()
    except FileNotFoundError:
        return "无 nvidia-smi"


class TrtRunner:
    """最小 TensorRT 运行时封装：torch 张量直接传指针，不依赖 pycuda。"""

    def __init__(self, engine_path, input_name="rgb", output_name="depth"):
        import tensorrt as trt
        self._trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        data = Path(engine_path).read_bytes()
        self.engine = runtime.deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError(f"反序列化失败: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.input_name, self.output_name = input_name, output_name
        try:
            dtype = self.engine.get_tensor_dtype(output_name)
            self.out_dtype = torch.float16 if dtype == trt.DataType.HALF \
                else torch.float32
        except AttributeError:
            self.out_dtype = torch.float32

    def infer(self, x):
        b, _, h, w = x.shape
        ctx = self.context
        ctx.set_input_shape(self.input_name, (b, 3, h, w))
        x = x.contiguous().float()
        out = torch.empty((b, 1, h, w), dtype=self.out_dtype, device=x.device)
        ctx.set_tensor_address(self.input_name, int(x.data_ptr()))
        ctx.set_tensor_address(self.output_name, int(out.data_ptr()))
        stream = torch.cuda.current_stream().cuda_stream
        if not ctx.execute_async_v3(stream):
            raise RuntimeError("execute_async_v3 返回 False")
        return out.float()


def time_call(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        fn()
        e1.record()
        events.append((e0, e1))
    torch.cuda.synchronize()
    times = [e0.elapsed_time(e1) for e0, e1 in events]
    times.sort()
    return {
        "median_ms": statistics.median(times),
        "p10_ms": times[int(0.1 * (len(times) - 1))],
        "p90_ms": times[int(0.9 * (len(times) - 1))],
        "iters": iters,
    }


@torch.no_grad()
def compare_frames(model, runner, frames, batch_size):
    """真实帧上 torch(fp32) vs TRT 的输出差与指标差。"""
    dev = next(model.parameters()).device
    torch_rows, trt_rows = [], []
    diff = {"max_abs": 0.0, "mean_abs": 0.0, "mean_rel": 0.0, "n_px": 0}
    for start in range(0, len(frames), batch_size):
        chunk = frames[start:start + batch_size]
        x = torch.cat([f[0] for f in chunk], dim=0).to(dev)
        gt = torch.cat([f[1] for f in chunk], dim=0).to(dev)
        valid = torch.cat([f[2] for f in chunk], dim=0).to(dev)
        ref = model(x)
        got = runner.infer(x)
        for i, f in enumerate(chunk):
            mt = depth_metrics(ref[i], gt[i], valid[i])
            mo = depth_metrics(got[i], gt[i], valid[i])
            torch_rows.append(mt)
            trt_rows.append(mo)
            d = pair_diff(got[i], ref[i], valid[i])
            n_px = int(valid[i].sum().item()) or 1
            diff["max_abs"] = max(diff["max_abs"], d["max_abs"])
            diff["mean_abs"] += d["mean_abs"] * n_px
            diff["mean_rel"] += d["mean_rel"] * n_px
            diff["n_px"] += n_px
    if diff["n_px"]:
        diff["mean_abs"] /= diff["n_px"]
        diff["mean_rel"] /= diff["n_px"]
    valid_t = [m for m in torch_rows if m is not None]
    valid_o = [m for m in trt_rows if m is not None]

    def mean_of(rows, key):
        return sum(r[key] for r in rows) / len(rows) if rows else None

    return {
        "n_frames": len(frames),
        "n_frames_with_gt": len(valid_t),
        "torch": {k: mean_of(valid_t, k) for k in ("abs_rel", "rmse", "delta1")},
        "trt": {k: mean_of(valid_o, k) for k in ("abs_rel", "rmse", "delta1")},
        "trt_vs_torch": diff,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, default="depth_320x640")
    p.add_argument("--onnx", type=str, default=None)
    p.add_argument("--engines-dir", type=str, default=str(REPO / "export/trt"))
    p.add_argument("--ckpt", type=str,
                   default=str(REPO / "weights/ckpt_P10_2_ms_unfreeze_best.pt"))
    p.add_argument("--use", type=str, default="ema",
                   choices=["model", "ema", "swa"])
    p.add_argument("--precisions", type=str, nargs="+", default=["fp32", "fp16"])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--root", type=str, default=None)
    p.add_argument("--scenes", type=str, nargs="+",
                   default=["canyon1", "rock_garden2", "canyon2"])
    p.add_argument("--n-frames", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=2,
                   help="精度对比时的分块大小")
    p.add_argument("--report", type=str, default=None)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("需要 GPU：本机 torch 没有 CUDA，请在有卡的节点上跑")
    torch.backends.cudnn.benchmark = True

    import onnx
    onnx_path = Path(args.onnx) if args.onnx else \
        REPO / "export/onnx" / f"{args.name}.onnx"
    graph_in = onnx.load(str(onnx_path), load_external_data=False).graph.input[0]
    h, w = [d.dim_value for d in graph_in.type.tensor_type.shape.dim][2:]

    model, _ = load_ckpt_model(args.ckpt, args.use, "cuda")
    report = {
        "name": args.name,
        "resolution": [h, w],
        "gpu": gpu_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "pytorch": {},
        "tensorrt": {},
        "numerics": {},
    }

    # ---------------- 延迟 + 显存 ----------------
    for b in args.batches:
        x = torch.randn(b, 3, h, w, device="cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        stats = time_call(lambda: model(x), args.warmup, args.iters)
        peak = torch.cuda.max_memory_allocated() / 2 ** 20
        stats.update({"batch": b, "peak_memory_mib": round(peak, 1),
                      "ms_per_image": round(stats["median_ms"] / b, 3)})
        report["pytorch"][f"batch{b}"] = stats
        print(f"[pt   fp32] batch={b} median={stats['median_ms']:.2f}ms "
              f"peak={peak:.0f}MiB")
        del x

    for prec in args.precisions:
        engine_path = Path(args.engines_dir) / f"{args.name}_{prec}.engine"
        if not engine_path.exists():
            print(f"[trt {prec}] 缺 {engine_path}，跳过")
            continue
        free_before, _ = torch.cuda.mem_get_info()
        runner = TrtRunner(engine_path)
        for b in args.batches:
            x = torch.randn(b, 3, h, w, device="cuda")
            stats = time_call(lambda: runner.infer(x), args.warmup, args.iters)
            free_after, _ = torch.cuda.mem_get_info()
            stats.update({
                "batch": b,
                "engine_mib": round(engine_path.stat().st_size / 2 ** 20, 1),
                "gpu_memory_delta_mib": round((free_before - free_after) / 2 ** 20, 1),
                "ms_per_image": round(stats["median_ms"] / b, 3),
            })
            report["tensorrt"].setdefault(prec, {})[f"batch{b}"] = stats
            print(f"[trt {prec}] batch={b} median={stats['median_ms']:.2f}ms "
                  f"mem_delta={stats['gpu_memory_delta_mib']:.0f}MiB")
            del x

        # ---------------- 真实帧精度 ----------------
        if args.root:
            frames = load_eval_frames(args.root, args.scenes, (h, w),
                                     args.n_frames, 0.3, 13.0)
            frames = [(pad_or_crop_to(r, h, w), g, v, t)
                      for r, g, v, t in frames]
            res = compare_frames(model, runner, frames, args.batch_size)
            report["numerics"][prec] = res
            t, o = res["torch"], res["trt"]
            print(f"[trt {prec}] n={res['n_frames_with_gt']} "
                  f"AbsRel torch={t['abs_rel']:.5f} trt={o['abs_rel']:.5f} "
                  f"| RMSE torch={t['rmse']:.4f} trt={o['rmse']:.4f} "
                  f"| out max|Δ|={res['trt_vs_torch']['max_abs']:.3e}")
        del runner
        torch.cuda.empty_cache()

    # 加速比
    for prec, per_batch in report["tensorrt"].items():
        for key, st in per_batch.items():
            base = report["pytorch"].get(key)
            if base:
                st["speedup_vs_torch"] = round(base["median_ms"] / st["median_ms"], 2)

    report_path = Path(args.report) if args.report else \
        Path(args.engines_dir) / f"{args.name}_bench.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(f"[bench] report -> {report_path}")


if __name__ == "__main__":
    main()
