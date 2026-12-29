"""Train Ultralytics YOLOv8 detector on prepared YOLO dataset and export ONNX weights."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO


def train_and_export_yolo(
    *,
    data_yaml: Path,
    model_cfg: str = "yolov8n.yaml",
    out_onnx: Path = Path("models/artifacts/argus_detector.onnx"),
    epochs: int = 2,
    imgsz: int = 320,
    batch: int = 8,
    project_dir: Path = Path("models/runs"),
) -> Path:
    """Train YOLOv8 on the cleaned ISR dataset and export a static-shape ONNX artifact."""
    model = YOLO(model_cfg)
    results = model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,
        project=str(project_dir.resolve()),
        name="argus_yolo",
        exist_ok=True,
        verbose=False,
        plots=False,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    last_pt = Path(results.save_dir) / "weights" / "last.pt"
    ckpt = best_pt if best_pt.exists() else last_pt

    trained = YOLO(str(ckpt))
    exported = Path(trained.export(format="onnx", imgsz=imgsz, opset=17, simplify=False))
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, out_onnx)

    raw_yaml = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = raw_yaml.get("names", {})
    if isinstance(names, dict):
        cls_list = [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x))]
    elif isinstance(names, list):
        cls_list = [str(x) for x in names]
    else:
        cls_list = []
    if cls_list:
        out_onnx.with_name("detector_classes.json").write_text(json.dumps(cls_list, indent=2), encoding="utf-8")

    return out_onnx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-yaml", type=Path, default=Path("data/generated/isr_yolo/data.yaml"))
    ap.add_argument("--model-cfg", type=str, default="yolov8n.yaml")
    ap.add_argument("--out-onnx", type=Path, default=Path("models/artifacts/argus_detector.onnx"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    out = train_and_export_yolo(
        data_yaml=args.data_yaml,
        model_cfg=args.model_cfg,
        out_onnx=args.out_onnx,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )
    print(f"Exported YOLOv8 ONNX detector: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
