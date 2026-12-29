"""Concurrent multi-camera worker manager rendering annotated frames and publishing telemetry."""

from __future__ import annotations

import threading
import time
from collections import deque

import cv2
import numpy as np

from argus_vision.config import CameraConfig, EngineSettings
from argus_vision.inference.engine import ArgusInferenceEngine
from argus_vision.schemas import FrameInferenceEvent
from argus_vision.streaming.feed_source import create_frame_source
from argus_vision.streaming.kafka_bus import TelemetryPublisher

_SEVERITY_COLOR = {
    "INFO": (212, 238, 18),
    "MEDIUM": (38, 191, 245),
    "HIGH": (48, 128, 255),
    "CRITICAL": (68, 68, 239),
}


def draw_tactical_overlay(frame_bgr: np.ndarray, event: FrameInferenceEvent) -> np.ndarray:
    """Render clean corner reticles, prioritized non-overlapping labels, and motion vectors."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # Prioritize CRITICAL/HIGH and highest-confidence detections for text tags
    sev_weight = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1, "INFO": 0}
    ordered = sorted(
        event.detections,
        key=lambda d: (sev_weight.get(d.severity, 0), d.confidence),
        reverse=True,
    )
    placed_labels: list[tuple[int, int, int, int]] = []

    for idx, det in enumerate(ordered):
        color = _SEVERITY_COLOR.get(det.severity, (212, 238, 18))
        x1 = max(1, min(w - 2, int(det.bbox.x1)))
        y1 = max(1, min(h - 2, int(det.bbox.y1)))
        x2 = max(x1 + 4, min(w - 1, int(det.bbox.x2)))
        y2 = max(y1 + 4, min(h - 1, int(det.bbox.y2)))

        # Crisp 4-corner tactical reticle brackets instead of heavy full-frame boxes
        c_len = max(6, min(14, (x2 - x1) // 3, (y2 - y1) // 3))
        thick = 2 if idx < 6 else 1
        cv2.line(canvas, (x1, y1), (x1 + c_len, y1), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (x1, y1), (x1, y1 + c_len), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (x2, y1), (x2 - c_len, y1), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (x2, y1), (x2, y1 + c_len), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (x1, y2), (x1 + c_len, y2), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (x1, y2), (x1, y2 - c_len), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (x2, y2), (x2 - c_len, y2), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (x2, y2), (x2, y2 - c_len), color, thick, cv2.LINE_AA)

        # Render concise pill labels on top 6 non-overlapping detections only
        if idx < 6:
            short_cls = det.attribute_label.replace("tactical_vehicle", "TACTICAL").replace("two_wheeler", "2W").replace("truck_cargo", "CARGO").upper()
            tag = f"T{det.track_id} {short_cls} {int(det.confidence * 100)}%"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            lx1 = max(2, min(w - tw - 8, x1))
            ly2 = max(th + 8, y1 - 2)
            ly1 = ly2 - th - 5
            lx2 = lx1 + tw + 6
            overlaps = any(
                not (lx2 < px1 or lx1 > px2 or ly2 < py1 or ly1 > py2)
                for (px1, py1, px2, py2) in placed_labels
            )
            if not overlaps:
                placed_labels.append((lx1, ly1, lx2, ly2))
                cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), (6, 11, 20), -1)
                cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), color, 1)
                cv2.putText(canvas, tag, (lx1 + 3, ly2 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)

        vx, vy = det.velocity_px_s
        if abs(vx) > 2.5 or abs(vy) > 2.5:
            cx = int((x1 + x2) * 0.5)
            cy = int((y1 + y2) * 0.5)
            tip = (int(cx + max(-28.0, min(28.0, vx * 0.32))), int(cy + max(-28.0, min(28.0, vy * 0.32))))
            cv2.arrowedLine(canvas, (cx, cy), tip, color, 1, tipLength=0.35)

    # Subtle 2px perimeter glow border if intrusion alert active (HUD overlays carry all text cleanly)
    if event.alert_triggered:
        border_col = _SEVERITY_COLOR.get(event.severity, (68, 68, 239))
        cv2.rectangle(canvas, (1, 1), (w - 2, h - 2), border_col, 2)
    return canvas


class MultiFeedStreamManager:
    """Runs background inference loops for all configured cameras and caches latest JPEGs/events."""

    def __init__(
        self,
        *,
        settings: EngineSettings,
        cameras: list[CameraConfig],
        engine: ArgusInferenceEngine | None = None,
        publisher: TelemetryPublisher | None = None,
    ) -> None:
        self._settings = settings
        self._cameras = {c.camera_id: c for c in cameras}
        self._engine = engine or ArgusInferenceEngine(settings=settings, cameras=cameras)
        self._publisher = publisher or TelemetryPublisher(settings)

        self._lock = threading.Lock()
        self._latest_jpegs: dict[str, bytes] = {}
        self._latest_events: dict[str, FrameInferenceEvent] = {}
        self._recent_events: deque[FrameInferenceEvent] = deque(maxlen=200)
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        """Start one background worker thread per configured camera."""
        if self._threads:
            return
        self._stop_event.clear()
        for cam in self._cameras.values():
            t = threading.Thread(
                target=self._run_camera_loop,
                args=(cam,),
                name=f"argus-cam-{cam.camera_id}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        """Signal all camera worker threads to stop and flush Kafka producer."""
        self._stop_event.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()
        self._publisher.close()

    def _run_camera_loop(self, camera: CameraConfig) -> None:
        source = create_frame_source(camera)
        frame_idx = 0
        interval = 1.0 / max(1.0, self._settings.target_fps)
        try:
            while not self._stop_event.is_set():
                loop_start = time.perf_counter()
                frame = source.read()
                if frame is None:
                    time.sleep(0.05)
                    continue
                self.process_and_record(camera, frame, frame_index=frame_idx)
                frame_idx += 1
                elapsed = time.perf_counter() - loop_start
                sleep_s = max(0.0, interval - elapsed)
                if sleep_s > 0:
                    self._stop_event.wait(sleep_s)
        finally:
            source.release()

    def process_and_record(
        self,
        camera: CameraConfig,
        frame_bgr: np.ndarray,
        *,
        frame_index: int,
    ) -> FrameInferenceEvent:
        """Run inference, encode annotated JPEG, store telemetry, and publish event."""
        event = self._engine.process_frame(camera, frame_bgr, frame_index=frame_index)
        annotated = draw_tactical_overlay(frame_bgr, event)
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        jpeg_bytes = buf.tobytes() if ok else b""

        with self._lock:
            self._latest_events[camera.camera_id] = event
            if jpeg_bytes:
                self._latest_jpegs[camera.camera_id] = jpeg_bytes
            self._recent_events.appendleft(event)

        self._publisher.publish(event)
        return event

    def get_cameras(self) -> list[CameraConfig]:
        return list(self._cameras.values())

    def get_camera(self, camera_id: str) -> CameraConfig | None:
        return self._cameras.get(camera_id)

    def get_latest_jpeg(self, camera_id: str) -> bytes | None:
        with self._lock:
            return self._latest_jpegs.get(camera_id)

    def get_latest_events(self) -> dict[str, FrameInferenceEvent]:
        with self._lock:
            return dict(self._latest_events)

    def get_recent_events(self, limit: int = 50) -> list[FrameInferenceEvent]:
        with self._lock:
            return list(self._recent_events)[:limit]

    def process_single_snapshot(self, camera_id: str, frame_bgr: np.ndarray) -> FrameInferenceEvent:
        cam = self._cameras.get(camera_id) or next(iter(self._cameras.values()))
        idx = (self._latest_events[cam.camera_id].frame_index + 1) if cam.camera_id in self._latest_events else 0
        return self.process_and_record(cam, frame_bgr, frame_index=idx)

    @property
    def engine(self) -> ArgusInferenceEngine:
        return self._engine

    @property
    def publisher_stats(self) -> dict[str, int]:
        return {
            "kafka_published": self._publisher.published_kafka,
            "http_published": self._publisher.published_http,
            "failures": self._publisher.failures,
        }
