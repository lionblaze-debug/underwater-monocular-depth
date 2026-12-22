"""用 TensorRT 从 ONNX 构建 fp32 / fp16 引擎，记录构建耗时与降精度层。

单独跑这个脚本需要一个可见 GPU：

    python export/build_trt.py --onnx export/onnx/depth_320x640.onnx \
        --name depth_320x640 --precision fp32 fp16

构建出来的 `.engine` 与 `<name>_<precision>.build.json` 写在 `--out-dir`
（默认 `export/trt/`），TensorRT 的 verbose 构建日志写到 `<out-dir>/logs/`。
verbose 日志是"哪些层跑在 fp16"的唯一可靠证据：TRT 10 删掉了
`ILayer.precision`，引擎里层也被融合改名，所以脚本同时尽力枚举层精度并原样
保存日志，不臆造逐层结论。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from common import REPO


class CollectLogger:
    """把 TensorRT 日志按 (级别, 文本) 收起来，既能打印也能事后解析。

    tensorrt.ILogger 是 pybind 类，必须真子类化后交给 Builder/Runtime，
    不能靠 __call__ 伪装。
    """

    def __init__(self, verbose=False, echo=False):
        import tensorrt as trt
        self.messages = []
        self.echo = echo
        outer = self

        class _PyLogger(trt.ILogger):
            def __init__(self):
                trt.ILogger.__init__(self)

            def log(self, severity, msg):
                outer.messages.append((str(severity), msg))
                if outer.echo:
                    print(f"[TRT][{severity}] {msg}")

        self._logger = _PyLogger()
        self._logger.min_severity = (trt.ILogger.Severity.VERBOSE if verbose
                                     else trt.ILogger.Severity.INFO)

    def as_logger(self):
        return self._logger


def gpu_info():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, check=False).stdout.strip()
        return out or "nvidia-smi 无输出"
    except FileNotFoundError:
        return "无 nvidia-smi"


def _dump_engine_info(engine, json_path):
    """把 IEngineInspector 的 JSON 落盘存档（TRT 10 的 JSON 只有层名，无精度）。"""
    import tensorrt as trt
    try:
        inspector = engine.create_engine_inspector()
        raw = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    except Exception:
        return None
    json_path.write_text(raw, encoding="utf-8")
    return str(json_path)


def parse_layer_precision(engine, logger_msgs, json_path):
    """
    逐层精度只能从 verbose 日志的 "Engine Layer Information" 段拿到：每行形如

        Layer(CaskConvolution): <name>, Tactic: 0x..., <in> (Half[...]) -> <out> (Half[...])

    该段列出的是**融合后的引擎层**及其实际输入/输出张量类型，据此判断某层是否
    真的跑在 fp16。TRT 10 已删除 `ILayer.precision`，Inspector 的 JSON 也不再带
    精度字段，所以这里以日志为准，并额外把 Inspector JSON 存档备用。
    """
    engine_info = _dump_engine_info(engine, json_path)

    layer_line = re.compile(r"^Layer\(([^)]+)\): (.*)$")
    dtype_pat = re.compile(r"\b(Half|Float|BF16|Int8|Int32|Bool)\[")
    tactic_split = re.compile(r", Tactic: 0x[0-9a-fA-F]+, ")

    rows = []
    started = False
    for _severity, msg in logger_msgs:
        for line in msg.splitlines():
            if not started:
                started = "Engine Layer Information:" in line
                continue
            m = layer_line.match(line.strip())
            if not m:
                continue
            op_type, body = m.group(1), m.group(2)
            parts = tactic_split.split(body, maxsplit=1)
            name = parts[0].strip()
            io = parts[1] if len(parts) > 1 else ""
            dtypes = sorted(set(dtype_pat.findall(io)))
            if not dtypes:
                continue
            if dtypes == ["Half"]:
                prec = "fp16"
            elif dtypes == ["Float"]:
                prec = "fp32"
            else:
                prec = "mixed(" + "+".join(dtypes) + ")"
            rows.append({"op": op_type, "name": name, "precision": prec})

    if not rows:
        return {"source": "无 Engine Layer Information 段（需 --verbose）",
                "engine_info_json": engine_info, "counts": {}, "layers": []}

    counts = {}
    by_op = {}
    for r in rows:
        counts[r["precision"]] = counts.get(r["precision"], 0) + 1
        by_op.setdefault(r["op"], {})
        by_op[r["op"]][r["precision"]] = \
            by_op[r["op"]].get(r["precision"], 0) + 1
    # 真正做计算的层（排除 Reformat/Constant 这类纯搬运层）
    compute = [r for r in rows if r["op"] not in
               ("Reformat", "MyelinReformat", "Constant", "Identity",
                "Shape", "Slice", "Shuffle")]
    fp32_compute = [r for r in compute if r["precision"] == "fp32"]
    return {
        "source": "verbose 日志 Engine Layer Information（融合后引擎层）",
        "engine_layers": len(rows),
        "compute_layers": len(compute),
        "counts": counts,
        "by_op_type": by_op,
        "fp32_compute_layers": fp32_compute[:80],
        "layers": rows[:400],
        "engine_info_json": engine_info,
    }


def build_one(onnx_path, out_dir, name, precision, shape, batch_min,
              batch_opt, batch_max, workspace_gb, verbose):
    import tensorrt as trt

    logger = CollectLogger(verbose=verbose)
    t_build0 = time.time()
    builder = trt.Builder(logger.as_logger())
    flags = 0
    try:
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    except AttributeError:
        pass
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger.as_logger())
    if not parser.parse(onnx_path.read_bytes()):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX 解析失败:\n" + "\n".join(errs))

    config = builder.create_builder_config()
    h, w = shape
    profile = builder.create_optimization_profile()
    profile.set_shape("rgb", (batch_min, 3, h, w), (batch_opt, 3, h, w),
                      (batch_max, 3, h, w))
    config.add_optimization_profile(profile)
    try:
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,
                                     int(workspace_gb * (1 << 30)))
    except AttributeError:
        config.max_workspace_size = int(workspace_gb * (1 << 30))

    fp16 = precision == "fp16"
    if fp16:
        if not builder.platform_has_fast_fp16:
            print("[build] 该 GPU 不支持快速 fp16，仍尝试构建")
        config.set_flag(trt.BuilderFlag.FP16)

    serialized = builder.build_serialized_network(network, config)
    build_s = time.time() - t_build0
    if serialized is None:
        fail_log = Path(out_dir, "logs", f"{name}_{precision}.log")
        fail_log.parent.mkdir(parents=True, exist_ok=True)
        fail_log.write_text(
            "\n".join(f"[{s}] {m}" for s, m in logger.messages), encoding="utf-8")
        raise RuntimeError(f"{precision} 引擎构建失败，详见日志 {fail_log}")

    engine_path = Path(out_dir, f"{name}_{precision}.engine")
    engine_path.write_bytes(serialized)
    log_path = Path(out_dir, "logs", f"{name}_{precision}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(f"[{s}] {m}" for s, m in logger.messages),
                        encoding="utf-8")

    runtime = trt.Runtime(logger.as_logger())
    engine = runtime.deserialize_cuda_engine(serialized)
    info = {
        "precision": precision,
        "engine": str(engine_path),
        "engine_mib": round(engine_path.stat().st_size / 2 ** 20, 1),
        "build_seconds": round(build_s, 1),
        "profile": {"min": [batch_min, 3, h, w], "opt": [batch_opt, 3, h, w],
                    "max": [batch_max, 3, h, w]},
        "tensorrt": trt.__version__,
        "gpu": gpu_info(),
        "platform_has_fast_fp16": bool(builder.platform_has_fast_fp16),
        "engine_n_layers": int(getattr(engine, "num_layers", -1)),
        "layer_precision": parse_layer_precision(
            engine, logger.messages,
            log_path.with_suffix(".engine_info.json")),
        "log": str(log_path),
    }
    print(f"[build] {precision}: {build_s:.1f}s, "
          f"{info['engine_mib']} MiB, layers={info['engine_n_layers']}")
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=str,
                   default=str(REPO / "export/onnx/depth_320x640.onnx"))
    p.add_argument("--name", type=str, default=None,
                   help="引擎名前缀，默认取 onnx 的 stem")
    p.add_argument("--out-dir", type=str, default=str(REPO / "export/trt"))
    p.add_argument("--precision", type=str, nargs="+", default=["fp32", "fp16"],
                   choices=["fp32", "fp16"])
    p.add_argument("--batch-min", type=int, default=1)
    p.add_argument("--batch-opt", type=int, default=4)
    p.add_argument("--batch-max", type=int, default=4)
    p.add_argument("--workspace-gb", type=float, default=4.0)
    p.add_argument("--verbose", action="store_true",
                   help="开 VERBOSE 构建日志（解析降精度层需要它）")
    p.add_argument("--report", type=str, default=None,
                   help="默认 <out-dir>/<name>_build.json")
    args = p.parse_args()

    onnx_path = Path(args.onnx)
    name = args.name or onnx_path.stem
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import onnx
    dims = onnx.load(str(onnx_path), load_external_data=False).graph.input[0]
    shape = [d.dim_value for d in dims.type.tensor_type.shape.dim][2:]
    if len(shape) != 2 or any(s <= 0 for s in shape):
        raise RuntimeError(f"ONNX 输入空间维不是静态的: {dims.type.tensor_type.shape}")
    print(f"[build] onnx={onnx_path} shape={shape} name={name}")

    results = []
    for prec in args.precision:
        try:
            results.append(build_one(onnx_path, out_dir, name, prec, shape,
                                     args.batch_min, args.batch_opt,
                                     args.batch_max, args.workspace_gb,
                                     args.verbose))
        except Exception as exc:  # 单个精度失败不影响另一份
            print(f"[build] {prec} 失败: {type(exc).__name__}: {exc}")
            results.append({"precision": prec, "build_seconds": None,
                            "error": f"{type(exc).__name__}: {exc}"})

    report = {"onnx": str(onnx_path), "name": name, "engines": results}
    report_path = Path(args.report) if args.report else \
        out_dir / f"{name}_build.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(f"[build] report -> {report_path}")


if __name__ == "__main__":
    main()
