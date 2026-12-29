"""Benchmark FP32 vs INT8 ONNX inference latency, FPS, and logit parity."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def _time_session(onnx_path: Path, sample: np.ndarray, *, warmup: int = 5, runs: int = 40) -> tuple[list[float], np.ndarray]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    for _ in range(warmup):
        sess.run(None, {in_name: sample})

    lat_ms: list[float] = []
    last_out = np.empty((0,), dtype=np.float32)
    for _ in range(runs):
        t0 = time.perf_counter()
        last_out = np.asarray(sess.run(None, {in_name: sample})[0], dtype=np.float32)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    return lat_ms, last_out


def benchmark_models(
    fp32_path: Path,
    int8_path: Path | None = None,
    *,
    input_shape: tuple[int, int, int, int] = (1, 3, 128, 128),
    runs: int = 40,
) -> dict[str, object]:
    rng = np.random.default_rng(42)
    sample = rng.normal(size=input_shape).astype(np.float32)

    fp32_ms, fp32_out = _time_session(fp32_path, sample, runs=runs)
    fp32_arr = np.asarray(fp32_ms, dtype=np.float64)
    report: dict[str, object] = {
        "fp32": {
            "path": str(fp32_path),
            "size_kb": round(fp32_path.stat().st_size / 1024.0, 1),
            "p50_ms": round(float(np.percentile(fp32_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(fp32_arr, 95)), 2),
            "mean_ms": round(float(np.mean(fp32_arr)), 2),
            "fps": round(1000.0 / max(0.05, float(np.mean(fp32_arr))), 1),
        }
    }

    if int8_path is not None and int8_path.exists():
        int8_ms, int8_out = _time_session(int8_path, sample, runs=runs)
        int8_arr = np.asarray(int8_ms, dtype=np.float64)
        mae = float(np.mean(np.abs(fp32_out - int8_out)))
        report["int8"] = {
            "path": str(int8_path),
            "size_kb": round(int8_path.stat().st_size / 1024.0, 1),
            "p50_ms": round(float(np.percentile(int8_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(int8_arr, 95)), 2),
            "mean_ms": round(float(np.mean(int8_arr)), 2),
            "fps": round(1000.0 / max(0.05, float(np.mean(int8_arr))), 1),
            "logit_mae_vs_fp32": round(mae, 5),
        }

    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", type=Path, required=True)
    ap.add_argument("--int8", type=Path, default=None)
    ap.add_argument("--height", type=int, default=128)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    res = benchmark_models(args.fp32, args.int8, input_shape=(1, 3, args.height, args.width), runs=args.runs)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
