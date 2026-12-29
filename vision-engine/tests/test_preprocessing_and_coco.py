"""Tests for OpenCV preprocessing ops and COCO-to-YOLO annotation cleaning pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from argus_vision.inference.nms import nms_xyxy, scale_boxes_from_letterbox
from argus_vision.preprocessing.frame_ops import (
    compute_blur_score,
    enhance_low_light_clahe,
    letterbox_image,
    prepare_classifier_crop,
    prepare_detector_tensor,
)
from generate_isr_dataset import generate_dataset
from prepare_coco_yolo import prepare_coco_datasets


def test_frame_preprocessing_and_letterbox_roundtrip() -> None:
    img = np.full((360, 640, 3), 30, dtype=np.uint8)
    img[100:220, 200:340] = 210

    assert compute_blur_score(img) > 0.0
    enhanced = enhance_low_light_clahe(img)
    assert enhanced.shape == img.shape

    tensor, lb = prepare_detector_tensor(img, input_size=(320, 320))
    assert tensor.shape == (1, 3, 320, 320)
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0

    # Roundtrip box scaling
    lb_box = np.array([[lb.pad_left + 100.0 * lb.scale, lb.pad_top + 100.0 * lb.scale, lb.pad_left + 340.0 * lb.scale, lb.pad_top + 220.0 * lb.scale]], dtype=np.float32)
    orig = scale_boxes_from_letterbox(lb_box, scale=lb.scale, pad_left=lb.pad_left, pad_top=lb.pad_top, orig_width=640, orig_height=360)
    assert np.allclose(orig[0], [100.0, 100.0, 340.0, 220.0], atol=1.5)

    crop = prepare_classifier_crop(img, (200, 100, 340, 220), input_size=128)
    assert crop is not None and crop.shape == (3, 128, 128)


def test_nms_suppresses_overlapping_box() -> None:
    boxes = np.array([[10, 10, 60, 60], [12, 12, 58, 58], [150, 150, 200, 200]], dtype=np.float32)
    scores = np.array([0.92, 0.70, 0.85], dtype=np.float32)
    keep = nms_xyxy(boxes, scores, iou_threshold=0.45)
    assert keep == [0, 2]


def test_coco_cleaning_drops_degenerate_boxes(tmp_path: Path) -> None:
    coco_dir = tmp_path / "coco"
    ann_path = generate_dataset(coco_dir, num_images=12, seed=7)
    summary = prepare_coco_datasets(
        coco_json=ann_path,
        images_dir=coco_dir / "images",
        yolo_out=tmp_path / "yolo",
        classifier_out=tmp_path / "chips",
        val_ratio=0.25,
    )
    assert summary.total_images == 12
    assert summary.dropped_invalid >= 2  # 2 degenerate boxes injected on frames 6 and 12
    assert summary.kept_annotations > 10
    assert (tmp_path / "yolo" / "data.yaml").exists()
    assert summary.cropped_chips == summary.kept_annotations
    lb_res = letterbox_image(np.zeros((180, 320, 3), dtype=np.uint8), target_size=(320, 320))
    assert lb_res.image_bgr.shape == (320, 320, 3)
