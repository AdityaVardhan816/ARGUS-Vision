"""Quantize FP32 ONNX models to INT8 using ONNX Runtime dynamic quantization."""

from __future__ import annotations

import argparse
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def quantize_to_int8(src_onnx: Path, dst_onnx: Path) -> dict[str, object]:
    """Quantize Conv/MatMul/Gemm weights to QUInt8 and report size compression ratio."""
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(src_onnx),
        model_output=str(dst_onnx),
        weight_type=QuantType.QUInt8,
    )
    src_kb = src_onnx.stat().st_size / 1024.0
    dst_kb = dst_onnx.stat().st_size / 1024.0
    return {
        "source": str(src_onnx),
        "quantized": str(dst_onnx),
        "fp32_kb": round(src_kb, 1),
        "int8_kb": round(dst_kb, 1),
        "size_reduction_pct": round((1.0 - dst_kb / max(1e-6, src_kb)) * 100.0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    args = ap.parse_args()
    report = quantize_to_int8(args.src, args.dst)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
