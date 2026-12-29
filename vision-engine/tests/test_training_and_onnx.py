"""End-to-end tests for PyTorch ResNet-18 training, YOLOv8 ONNX export, INT8 quantization, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from argus_vision.inference.classifier import OnnxResNetClassifier
from argus_vision.inference.detector import OnnxYoloDetector
from benchmark_inference import benchmark_models
from generate_isr_dataset import generate_dataset
from prepare_coco_yolo import prepare_coco_datasets
from quantize_onnx import quantize_to_int8
from train_classifier import train_and_export
from train_yolo import train_and_export_yolo


def test_resnet_and_yolo_training_onnx_export_and_quantization(tmp_path: Path) -> None:
    coco_dir = tmp_path / "coco"
    ann_path = generate_dataset(coco_dir, num_images=24, seed=11)
    yolo_dir = tmp_path / "yolo"
    chips_dir = tmp_path / "chips"
    prepare_coco_datasets(
        coco_json=ann_path,
        images_dir=coco_dir / "images",
        yolo_out=yolo_dir,
        classifier_out=chips_dir,
        val_ratio=0.25,
    )

    artifacts = tmp_path / "artifacts"
    clf_metrics = train_and_export(
        data_dir=chips_dir,
        out_dir=artifacts,
        arch="resnet18",
        epochs=1,
        batch_size=8,
        img_size=128,
        pretrained=False,
    )
    fp32_clf = Path(str(clf_metrics["onnx_path"]))
    assert fp32_clf.exists()

    int8_clf = artifacts / "argus_resnet18_int8.onnx"
    q_report = quantize_to_int8(fp32_clf, int8_clf)
    assert int8_clf.exists()
    assert float(q_report["int8_kb"]) < float(q_report["fp32_kb"])

    bench = benchmark_models(fp32_clf, int8_clf, input_shape=(1, 3, 128, 128), runs=10)
    assert float(bench["fp32"]["p50_ms"]) > 0.0
    assert float(bench["int8"]["fps"]) > 0.0

    # Verify OnnxResNetClassifier loads and executes batched crops
    clf = OnnxResNetClassifier(fp32_clf, classes_path=artifacts / "classes.json", input_size=128)
    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    preds = clf.predict_batch(frame, [(20.0, 20.0, 90.0, 90.0), (120.0, 60.0, 210.0, 140.0)])
    assert len(preds) == 2
    assert all(0.0 <= p[1] <= 1.0 for p in preds)

    # Verify Ultralytics YOLOv8n training -> ONNX export -> OnnxYoloDetector inference
    yolo_onnx = train_and_export_yolo(
        data_yaml=yolo_dir / "data.yaml",
        model_cfg="yolov8n.yaml",
        out_onnx=artifacts / "argus_detector.onnx",
        epochs=1,
        imgsz=160,
        batch=4,
        project_dir=tmp_path / "runs",
    )
    assert yolo_onnx.exists()
    det = OnnxYoloDetector(yolo_onnx, conf_threshold=0.01, iou_threshold=0.45)
    # Smoke call must complete cleanly returning list[RawDetection]
    out_dets = det.detect(frame)
    assert isinstance(out_dets, list)
