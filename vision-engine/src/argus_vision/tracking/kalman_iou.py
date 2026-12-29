"""Constant-velocity Kalman filter + IoU multi-object tracker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from argus_vision.inference.nms import compute_iou_matrix


@dataclass(frozen=True)
class DetectionInput:
    """Single unassociated frame detection."""

    bbox_xyxy: tuple[float, float, float, float]
    label: str
    attribute_label: str
    confidence: float
    attribute_confidence: float


@dataclass
class TrackState:
    """Active tracked object with Kalman state [cx, cy, w, h, vx, vy] and velocity."""

    track_id: int
    label: str
    attribute_label: str
    confidence: float
    attribute_confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    velocity_px_s: tuple[float, float]
    hits: int
    missed: int


class _BoxKalmanFilter:
    """Lightweight 6-state linear Kalman filter [cx, cy, w, h, vx, vy]."""

    def __init__(self, bbox_xyxy: tuple[float, float, float, float]) -> None:
        cx, cy, w, h = self._to_cxcywh(bbox_xyxy)
        self.x = np.array([cx, cy, w, h, 0.0, 0.0], dtype=np.float32)
        self.P = np.diag([16.0, 16.0, 25.0, 25.0, 100.0, 100.0]).astype(np.float32)
        self.Q = np.diag([1.0, 1.0, 1.5, 1.5, 8.0, 8.0]).astype(np.float32)
        self.R = np.diag([4.0, 4.0, 6.0, 6.0]).astype(np.float32)
        self.H = np.eye(4, 6, dtype=np.float32)

    @staticmethod
    def _to_cxcywh(b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        w = max(2.0, b[2] - b[0])
        h = max(2.0, b[3] - b[1])
        return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5, w, h)

    def predict(self, dt: float) -> tuple[float, float, float, float]:
        f = np.eye(6, dtype=np.float32)
        f[0, 4] = dt
        f[1, 5] = dt
        self.x = f @ self.x
        self.P = f @ self.P @ f.T + self.Q
        return self.bbox_xyxy

    def update(self, bbox_xyxy: tuple[float, float, float, float]) -> None:
        z = np.array(self._to_cxcywh(bbox_xyxy), dtype=np.float32)
        y = z - (self.H @ self.x)
        s = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        eye = np.eye(6, dtype=np.float32)
        self.P = (eye - k @ self.H) @ self.P

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        cx, cy, w, h = float(self.x[0]), float(self.x[1]), max(2.0, float(self.x[2])), max(2.0, float(self.x[3]))
        return (cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)

    @property
    def velocity(self) -> tuple[float, float]:
        return (float(self.x[4]), float(self.x[5]))


class _InternalTrack:
    def __init__(self, track_id: int, det: DetectionInput) -> None:
        self.track_id = track_id
        self.kf = _BoxKalmanFilter(det.bbox_xyxy)
        self.label = det.label
        self.attribute_label = det.attribute_label
        self.confidence = det.confidence
        self.attribute_confidence = det.attribute_confidence
        self.hits = 1
        self.missed = 0


class KalmanIoUTracker:
    """Multi-object tracker associating Kalman-predicted boxes via IoU greedy matching."""

    def __init__(self, *, iou_threshold: float = 0.20, max_age: int = 8) -> None:
        self._iou_threshold = iou_threshold
        self._max_age = max_age
        self._next_id = 1
        self._tracks: list[_InternalTrack] = []

    def update(self, detections: list[DetectionInput], *, dt: float = 0.1) -> list[TrackState]:
        """Predict existing tracks, match new detections by IoU, and return active tracks."""
        dt = max(0.01, float(dt))
        predicted_boxes: list[tuple[float, float, float, float]] = []
        for trk in self._tracks:
            predicted_boxes.append(trk.kf.predict(dt))
            trk.missed += 1

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        if self._tracks and detections:
            trk_arr = np.asarray(predicted_boxes, dtype=np.float32)
            det_arr = np.asarray([d.bbox_xyxy for d in detections], dtype=np.float32)
            iou_mat = compute_iou_matrix(trk_arr, det_arr)

            # Greedy global maximum-IoU assignment
            flat_order = np.argsort(iou_mat, axis=None)[::-1]
            n_det = len(detections)
            for flat_idx in flat_order:
                ti = int(flat_idx // n_det)
                di = int(flat_idx % n_det)
                if iou_mat[ti, di] < self._iou_threshold:
                    break
                if ti in matched_tracks or di in matched_dets:
                    continue
                matched_tracks.add(ti)
                matched_dets.add(di)

                trk = self._tracks[ti]
                det = detections[di]
                trk.kf.update(det.bbox_xyxy)
                trk.label = det.label
                trk.attribute_label = det.attribute_label
                trk.confidence = det.confidence
                trk.attribute_confidence = det.attribute_confidence
                trk.hits += 1
                trk.missed = 0

        for di, det in enumerate(detections):
            if di not in matched_dets:
                self._tracks.append(_InternalTrack(self._next_id, det))
                self._next_id += 1

        self._tracks = [t for t in self._tracks if t.missed <= self._max_age]

        active: list[TrackState] = []
        for trk in self._tracks:
            if trk.missed == 0:
                active.append(
                    TrackState(
                        track_id=trk.track_id,
                        label=trk.label,
                        attribute_label=trk.attribute_label,
                        confidence=trk.confidence,
                        attribute_confidence=trk.attribute_confidence,
                        bbox_xyxy=trk.kf.bbox_xyxy,
                        velocity_px_s=trk.kf.velocity,
                        hits=trk.hits,
                        missed=trk.missed,
                    )
                )
        return active
