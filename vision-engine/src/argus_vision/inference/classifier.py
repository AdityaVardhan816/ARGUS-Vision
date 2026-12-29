"""ONNX Runtime ResNet-18 attribute classifier for cropped detection ROIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort

from argus_vision.preprocessing.frame_ops import prepare_classifier_crop

DEFAULT_ATTR_CLASSES = [
    "civilian_sedan",
    "heavy_truck",
    "maritime_vessel",
    "fixed_wing",
    "quadcopter_uav",
    "personnel",
]


class ClassifierBackend(Protocol):
    """Protocol implemented by ROI attribute classifiers."""

    def predict_batch(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: list[tuple[float, float, float, float]],
        fallback_labels: list[str] | None = None,
    ) -> list[tuple[str, float]]: ...


class OnnxResNetClassifier:
    """Batched ONNX Runtime ResNet-18 attribute classifier for detected targets."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        classes_path: str | Path | None = None,
        classes: list[str] | None = None,
        input_size: int = 128,
        providers: list[str] | None = None,
    ) -> None:
        self._path = Path(model_path)
        if classes is not None:
            self._classes = list(classes)
        elif classes_path is not None and Path(classes_path).exists():
            self._classes = list(json.loads(Path(classes_path).read_text(encoding="utf-8")))
        else:
            self._classes = list(DEFAULT_ATTR_CLASSES)

        self._input_size = int(input_size)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self._path),
            sess_options=sess_opts,
            providers=providers or ["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        in_shape = self._session.get_inputs()[0].shape
        if len(in_shape) == 4 and isinstance(in_shape[2], int):
            self._input_size = int(in_shape[2])

        dummy = np.zeros((1, 3, self._input_size, self._input_size), dtype=np.float32)
        self._session.run(None, {self._input_name: dummy})

    def predict_batch(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: list[tuple[float, float, float, float]],
        fallback_labels: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        if not boxes_xyxy:
            return []

        tensors: list[np.ndarray] = []
        valid_indices: list[int] = []
        for idx, box in enumerate(boxes_xyxy):
            chw = prepare_classifier_crop(frame_bgr, box, input_size=self._input_size)
            if chw is not None:
                tensors.append(chw)
                valid_indices.append(idx)

        results: list[tuple[str, float]] = [
            ((fallback_labels[i] if fallback_labels and i < len(fallback_labels) else "unknown"), 0.5)
            for i in range(len(boxes_xyxy))
        ]
        if not tensors:
            return results

        batch = np.stack(tensors, axis=0).astype(np.float32)
        logits = np.asarray(self._session.run(None, {self._input_name: batch})[0], dtype=np.float32)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / np.sum(exp, axis=1, keepdims=True)

        for row_idx, box_idx in enumerate(valid_indices):
            cls_idx = int(np.argmax(probs[row_idx]))
            conf = float(probs[row_idx, cls_idx])
            label = self._classes[cls_idx] if cls_idx < len(self._classes) else f"attr_{cls_idx}"
            results[box_idx] = (label, conf)
        return results


class PassthroughClassifier:
    """Lightweight fallback mapping detector labels to tactical attributes when ONNX is absent."""

    _MAP = {
        "vehicle": "civilian_sedan",
        "truck_cargo": "heavy_truck",
        "vessel": "maritime_vessel",
        "aircraft": "fixed_wing",
        "uav_drone": "quadcopter_uav",
        "person": "personnel",
    }

    def predict_batch(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: list[tuple[float, float, float, float]],
        fallback_labels: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        for idx in range(len(boxes_xyxy)):
            base = fallback_labels[idx] if fallback_labels and idx < len(fallback_labels) else "vehicle"
            out.append((self._MAP.get(base, base), 0.78))
        return out
