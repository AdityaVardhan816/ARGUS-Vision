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
    """Render tactical HUD overlays, bounding boxes, velocity arrows, and latency telemetry."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    for det in event.detections:
        color = _SEVERITY_COLOR.get(det.severity, (212, 238, 18))
        x1, y1, x2, y2 = int(det.bbox.x1), int(det.bbox.y1), int(det.bbox.x2), int(det.bbox.y2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        # Corner reticles
        c_len = max(6, min(14, (x2 - x1) // 3))
        cv2.line(canvas, (x1, y1), (x1 + c_len, y1), (255, 255, 255), 2)
        cv2.line(canvas, (x1, y1), (x1, y1 + c_len), (255, 255, 255), 2)

        tag = f"T{det.track_id} {det.attribute_label} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 6, ty), (10, 15, 26), -1)
        cv2.putText(canvas, tag, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

        vx, vy = det.velocity_px_s
        cx = int((x1 + x2) * 0.5)
        cy = int((y1 + y2) * 0.5)
        tip = (int(cx + max(-35.0, min(35.0, vx * 0.35))), int(cy + max(-35.0, min(35.0, vy * 0.35))))
        cv2.arrowedLine(canvas, (cx, cy), tip, color, 1, tipLength=0.35)

    # Top HUD strip
    cv2.rectangle(canvas, (0, 0), (w, 26), (8, 12, 22), -1)
    hud_left = f"{event.camera_id} | {event.sector} | TRACKS: {len(event.detections)}"
    hud_right = f"{event.inference_ms:.1f} ms | {event.fps_estimate:.0f} FPS"
    cv2.putText(canvas, hud_left, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, hud_right, (w - 155, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (18, 238, 212), 1, cv2.LINE_AA)

    if event.alert_triggered:
        cv2.rectangle(canvas, (0, h - 22), (w, h), (40, 18, 110), -1)
        cv2.putText(
            canvas,
            f"ALERT [{event.severity}]: {event.alert_reason or ''}"[:74],
            (8, h - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 220, 220),
            1,
            cv2.LINE_AA,
        )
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
