"""Two-stage ARGUS CV inference pipeline: preprocess -> detect -> classify -> track -> geo-pin."""

from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from argus_vision.config import CameraConfig, EngineSettings
from argus_vision.geo.homography import GeoProjector
from argus_vision.inference.classifier import (
    ClassifierBackend,
    OnnxResNetClassifier,
    PassthroughClassifier,
)
from argus_vision.inference.detector import (
    ContrastContourFallbackDetector,
    DetectorBackend,
    OnnxYoloDetector,
)
from argus_vision.preprocessing.frame_ops import compute_blur_score, enhance_low_light_clahe
from argus_vision.schemas import (
    BoundingBox,
    FrameInferenceEvent,
    GeoPoint,
    SeverityLevel,
    TrackedDetection,
)
from argus_vision.tracking.kalman_iou import DetectionInput, KalmanIoUTracker

HIGH_PRIORITY_CLASSES = {"uav_drone", "tactical_vehicle", "quadcopter_uav", "aircraft", "fixed_wing"}
MEDIUM_PRIORITY_CLASSES = {"truck_cargo", "vehicle", "two_wheeler", "heavy_truck", "vessel", "maritime_vessel"}


def _severity_rank(level: SeverityLevel) -> int:
    return {"INFO": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}[level]


class ArgusInferenceEngine:
    """Thread-safe per-camera CV inference orchestrator."""

    def __init__(
        self,
        *,
        settings: EngineSettings,
        cameras: list[CameraConfig],
        detector: DetectorBackend | None = None,
        classifier: ClassifierBackend | None = None,
    ) -> None:
        self._settings = settings
        self._detector = detector or self._build_detector(settings)
        self._classifier = classifier or self._build_classifier(settings)
        self._trackers: dict[str, KalmanIoUTracker] = {
            cam.camera_id: KalmanIoUTracker(iou_threshold=0.20, max_age=8) for cam in cameras
        }
        self._projectors: dict[str, GeoProjector] = {
            cam.camera_id: GeoProjector(
                src_points=cam.homography_src,
                dst_points=cam.homography_dst,
                fallback_lat=cam.lat,
                fallback_lng=cam.lng,
                geofence_polygon=cam.geofence_polygon,
            )
            for cam in cameras
        }
        self._last_frame_ts: dict[str, float] = {}

    @staticmethod
    def _build_detector(settings: EngineSettings) -> DetectorBackend:
        path = Path(settings.detector_onnx_path)
        if path.exists():
            classes: list[str] | None = None
            det_cls_file = path.with_name("detector_classes.json")
            cls_file = det_cls_file if det_cls_file.exists() else Path(settings.classifier_classes_path)
            if cls_file.exists():
                loaded = json.loads(cls_file.read_text(encoding="utf-8"))
                if isinstance(loaded, list) and loaded:
                    classes = [str(item) for item in loaded]
            return OnnxYoloDetector(
                path,
                classes=classes,
                conf_threshold=settings.conf_threshold,
                iou_threshold=settings.iou_threshold,
            )
        return ContrastContourFallbackDetector()

    @staticmethod
    def _build_classifier(settings: EngineSettings) -> ClassifierBackend:
        path = Path(settings.classifier_onnx_path)
        if path.exists():
            return OnnxResNetClassifier(path, classes_path=settings.classifier_classes_path)
        return PassthroughClassifier()

    def process_frame(
        self,
        camera: CameraConfig,
        frame_bgr: np.ndarray,
        *,
        frame_index: int,
    ) -> FrameInferenceEvent:
        """Run full CV pipeline on a single frame and return structured telemetry event."""
        t_start = time.perf_counter()
        prev_t = self._last_frame_ts.get(camera.camera_id)
        dt = (t_start - prev_t) if prev_t is not None else (1.0 / max(1.0, self._settings.target_fps))
        self._last_frame_ts[camera.camera_id] = t_start

        blur = compute_blur_score(frame_bgr)
        work_frame = enhance_low_light_clahe(frame_bgr) if self._settings.use_clahe else frame_bgr

        d0 = time.perf_counter()
        raw_dets = self._detector.detect(work_frame)
        d1 = time.perf_counter()

        c0 = time.perf_counter()
        boxes = [d.bbox_xyxy for d in raw_dets]
        labels = [d.label for d in raw_dets]
        attrs = self._classifier.predict_batch(work_frame, boxes, fallback_labels=labels)
        c1 = time.perf_counter()

        k0 = time.perf_counter()
        tracker = self._trackers.setdefault(camera.camera_id, KalmanIoUTracker())
        det_inputs = [
            DetectionInput(
                bbox_xyxy=d.bbox_xyxy,
                label=d.label,
                attribute_label=attrs[i][0],
                confidence=d.confidence,
                attribute_confidence=attrs[i][1],
            )
            for i, d in enumerate(raw_dets)
        ]
        tracks = tracker.update(det_inputs, dt=dt)
        k1 = time.perf_counter()

        projector = self._projectors.setdefault(
            camera.camera_id,
            GeoProjector(
                src_points=camera.homography_src,
                dst_points=camera.homography_dst,
                fallback_lat=camera.lat,
                fallback_lng=camera.lng,
                geofence_polygon=camera.geofence_polygon,
            ),
        )

        tracked_items: list[TrackedDetection] = []
        max_sev: SeverityLevel = "INFO"
        alert_reasons: list[str] = []

        for trk in tracks:
            bbox = BoundingBox(
                x1=trk.bbox_xyxy[0],
                y1=trk.bbox_xyxy[1],
                x2=trk.bbox_xyxy[2],
                y2=trk.bbox_xyxy[3],
            )
            bx, by = bbox.bottom_center
            lat, lng, in_zone = projector.project_pixel(bx, by)

            sev: SeverityLevel = "INFO"
            if in_zone and (trk.label in HIGH_PRIORITY_CLASSES or trk.attribute_label in HIGH_PRIORITY_CLASSES):
                sev = "CRITICAL"
                alert_reasons.append(f"Restricted zone aerial intrusion: {trk.attribute_label} (#T{trk.track_id})")
            elif in_zone:
                sev = "HIGH"
                alert_reasons.append(f"Geofence perimeter entry: {trk.label} (#T{trk.track_id})")
            elif trk.label in HIGH_PRIORITY_CLASSES or trk.attribute_label in HIGH_PRIORITY_CLASSES:
                sev = "HIGH"
                alert_reasons.append(f"Aerial target tracked: {trk.attribute_label} (#T{trk.track_id})")
            elif trk.label in MEDIUM_PRIORITY_CLASSES:
                sev = "MEDIUM"

            if _severity_rank(sev) > _severity_rank(max_sev):
                max_sev = sev

            tracked_items.append(
                TrackedDetection(
                    track_id=trk.track_id,
                    label=trk.label,
                    attribute_label=trk.attribute_label,
                    confidence=round(trk.confidence, 4),
                    attribute_confidence=round(trk.attribute_confidence, 4),
                    bbox=bbox,
                    velocity_px_s=(round(trk.velocity_px_s[0], 2), round(trk.velocity_px_s[1], 2)),
                    geo=GeoPoint(lat=round(lat, 6), lng=round(lng, 6), in_restricted_zone=in_zone),
                    severity=sev,
                )
            )

        t_end = time.perf_counter()
        total_ms = (t_end - t_start) * 1000.0
        detect_ms = (d1 - d0) * 1000.0
        classify_ms = (c1 - c0) * 1000.0
        track_ms = (k1 - k0) * 1000.0

        return FrameInferenceEvent(
            event_id=f"evt_{uuid.uuid4().hex[:12]}",
            camera_id=camera.camera_id,
            camera_name=camera.name,
            sector=camera.sector,
            frame_index=frame_index,
            timestamp_utc=datetime.now(UTC).isoformat(),
            inference_ms=round(total_ms, 2),
            detect_ms=round(detect_ms, 2),
            classify_ms=round(classify_ms, 2),
            track_ms=round(track_ms, 2),
            fps_estimate=round(1000.0 / max(0.5, total_ms), 1),
            blur_score=round(blur, 2),
            detections=tracked_items,
            alert_triggered=bool(alert_reasons),
            alert_reason="; ".join(alert_reasons[:2]) if alert_reasons else None,
            severity=max_sev,
        )
