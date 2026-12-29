"""ONNX Runtime YOLO-compatible object detector with OpenCV contour fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import onnxruntime as ort

from argus_vision.inference.nms import nms_xyxy, scale_boxes_from_letterbox
from argus_vision.preprocessing.frame_ops import prepare_detector_tensor

DEFAULT_ISR_CLASSES = [
    "person",
    "tactical_vehicle",
    "truck_cargo",
    "two_wheeler",
    "uav_drone",
    "vehicle",
]


@dataclass(frozen=True)
class RawDetection:
    """Single detector prediction in original frame coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    label: str
    confidence: float


class DetectorBackend(Protocol):
    """Protocol implemented by all object detector backends."""

    def detect(self, frame_bgr: np.ndarray) -> list[RawDetection]: ...


class OnnxYoloDetector:
    """ONNX Runtime inference wrapper for YOLOv8 / single-head detection models."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        classes: list[str] | None = None,
        input_size: tuple[int, int] = (320, 320),
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        providers: list[str] | None = None,
    ) -> None:
        self._path = Path(model_path)
        self._classes = classes or list(DEFAULT_ISR_CLASSES)
        self._input_size = input_size
        self._conf_threshold = float(conf_threshold)
        self._iou_threshold = float(iou_threshold)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        chosen_providers = providers or ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(self._path), sess_options=sess_opts, providers=chosen_providers)
        self._input_name = self._session.get_inputs()[0].name

        # Infer expected spatial dimensions if static
        in_shape = self._session.get_inputs()[0].shape
        if len(in_shape) == 4 and isinstance(in_shape[2], int) and isinstance(in_shape[3], int):
            self._input_size = (int(in_shape[3]), int(in_shape[2]))

        # Warm-up pass to amortize ONNX Runtime first-inference buffer allocation
        dummy = np.zeros((1, 3, self._input_size[1], self._input_size[0]), dtype=np.float32)
        self._session.run(None, {self._input_name: dummy})

    @property
    def model_path(self) -> Path:
        return self._path

    def detect(self, frame_bgr: np.ndarray) -> list[RawDetection]:
        orig_h, orig_w = frame_bgr.shape[:2]
        tensor, lb = prepare_detector_tensor(frame_bgr, input_size=self._input_size)
        outputs = self._session.run(None, {self._input_name: tensor})
        raw = np.asarray(outputs[0], dtype=np.float32)

        # Handle both YOLOv8 (1, 4+C, N) and transposed (1, N, 4+C) layouts
        if raw.ndim == 3:
            raw = raw[0]
        if raw.ndim != 2:
            return []
        if raw.shape[0] < raw.shape[1] and raw.shape[0] <= 128:
            raw = raw.T

        if raw.shape[1] < 5:
            return []

        cx_cy_wh = raw[:, :4]
        class_scores = raw[:, 4:]
        if class_scores.shape[1] == 0:
            return []

        best_cls_ids = np.argmax(class_scores, axis=1)
        best_scores = class_scores[np.arange(len(raw)), best_cls_ids]

        mask = best_scores >= self._conf_threshold
        if not np.any(mask):
            return []

        cx_cy_wh = cx_cy_wh[mask]
        best_cls_ids = best_cls_ids[mask]
        best_scores = best_scores[mask]

        # If model outputs normalized [0, 1] coords, scale to input pixels
        if np.max(cx_cy_wh) <= 1.5:
            cx_cy_wh = cx_cy_wh.copy()
            cx_cy_wh[:, [0, 2]] *= float(self._input_size[0])
            cx_cy_wh[:, [1, 3]] *= float(self._input_size[1])

        boxes_lb = np.empty_like(cx_cy_wh)
        boxes_lb[:, 0] = cx_cy_wh[:, 0] - cx_cy_wh[:, 2] * 0.5
        boxes_lb[:, 1] = cx_cy_wh[:, 1] - cx_cy_wh[:, 3] * 0.5
        boxes_lb[:, 2] = cx_cy_wh[:, 0] + cx_cy_wh[:, 2] * 0.5
        boxes_lb[:, 3] = cx_cy_wh[:, 1] + cx_cy_wh[:, 3] * 0.5

        keep = nms_xyxy(boxes_lb, best_scores, iou_threshold=self._iou_threshold)
        if not keep:
            return []

        boxes_scaled = scale_boxes_from_letterbox(
            boxes_lb[keep],
            scale=lb.scale,
            pad_left=lb.pad_left,
            pad_top=lb.pad_top,
            orig_width=orig_w,
            orig_height=orig_h,
        )
        kept_scores = best_scores[keep]
        kept_cls = best_cls_ids[keep]

        results: list[RawDetection] = []
        for idx in range(len(keep)):
            cid = int(kept_cls[idx])
            label = self._classes[cid] if cid < len(self._classes) else f"class_{cid}"
            b = boxes_scaled[idx]
            results.append(
                RawDetection(
                    bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    label=label,
                    confidence=float(np.clip(kept_scores[idx], 0.0, 1.0)),
                )
            )
        return results


class ContrastContourFallbackDetector:
    """Deterministic OpenCV contrast/edge fallback detector when ONNX weights are unavailable."""

    def __init__(self, *, min_area: int = 180, max_area: int = 40000) -> None:
        self._min_area = min_area
        self._max_area = max_area

    def detect(self, frame_bgr: np.ndarray) -> list[RawDetection]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        bg = cv2.GaussianBlur(gray, (51, 51), 0)
        diff = cv2.absdiff(blurred, bg)
        _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), dtype=np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes: list[list[float]] = []
        scores: list[float] = []
        labels: list[str] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self._min_area or area > self._max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 10 or h < 10:
                continue
            aspect = w / float(max(1, h))
            roi = frame_bgr[y : y + h, x : x + w]
            mean_bgr = roi.mean(axis=(0, 1))
            # Heuristic class seeding before ResNet attribute refinement
            if aspect > 2.2 and w > 38:
                lbl = "truck_cargo" if area > 1400 else "aircraft"
            elif mean_bgr[0] > mean_bgr[2] + 15 and area > 700:
                lbl = "vessel"
            elif area < 600 and abs(aspect - 1.0) < 0.6:
                lbl = "uav_drone"
            else:
                lbl = "vehicle"

            conf = float(np.clip(0.55 + min(0.40, area / 4000.0), 0.55, 0.95))
            boxes.append([float(x), float(y), float(x + w), float(y + h)])
            scores.append(conf)
            labels.append(lbl)

        if not boxes:
            return []
        box_arr = np.asarray(boxes, dtype=np.float32)
        score_arr = np.asarray(scores, dtype=np.float32)
        keep = nms_xyxy(box_arr, score_arr, iou_threshold=0.45)
        return [
            RawDetection(
                bbox_xyxy=(float(box_arr[i, 0]), float(box_arr[i, 1]), float(box_arr[i, 2]), float(box_arr[i, 3])),
                label=labels[i],
                confidence=float(score_arr[i]),
            )
            for i in keep
        ]
