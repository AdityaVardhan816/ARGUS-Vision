"""FastAPI application exposing live CV stream snapshots, MJPEG feeds, upload inference, and Prometheus metrics."""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from argus_vision.config import CameraConfig, EngineSettings, load_cameras, load_settings
from argus_vision.schemas import FrameInferenceEvent
from argus_vision.streaming.feed_source import SyntheticISRSource
from argus_vision.streaming.pipeline import MultiFeedStreamManager

FRAMES_PROCESSED = Counter("argus_frames_processed_total", "Total frames processed", ["camera_id"])
INFERENCE_LATENCY = Histogram("argus_inference_latency_seconds", "End-to-end frame inference latency")
ACTIVE_TRACKS = Gauge("argus_active_tracks", "Currently tracked objects", ["camera_id"])

_DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "cameras.yaml"


def create_app(
    *,
    settings: EngineSettings | None = None,
    cameras: list[CameraConfig] | None = None,
    start_background_streams: bool = True,
) -> FastAPI:
    """Application factory supporting both live deployment and isolated FastAPI TestClient tests."""
    cfg_settings = settings or load_settings()
    cfg_path = Path(os.getenv("ARGUS_CAMERAS_CONFIG", str(_DEFAULT_CONFIG)))
    cfg_cameras = cameras or load_cameras(cfg_path)
    manager = MultiFeedStreamManager(settings=cfg_settings, cameras=cfg_cameras)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if start_background_streams:
            manager.start()
        yield
        manager.stop()

    app = FastAPI(
        title="ARGUS-Vision Inference Engine",
        version="0.1.0",
        description="Real-time multi-feed CV inference, Kalman-IoU tracking, and Kafka telemetry emitter.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "cameras_configured": len(manager.get_cameras()),
            "publisher": manager.publisher_stats,
        }

    @app.get("/metrics")
    def metrics() -> Response:
        for cam_id, evt in manager.get_latest_events().items():
            ACTIVE_TRACKS.labels(camera_id=cam_id).set(len(evt.detections))
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/api/v1/cameras")
    def list_cameras() -> list[dict[str, object]]:
        latest = manager.get_latest_events()
        rows: list[dict[str, object]] = []
        for cam in manager.get_cameras():
            evt = latest.get(cam.camera_id)
            rows.append(
                {
                    "camera_id": cam.camera_id,
                    "name": cam.name,
                    "sector": cam.sector,
                    "lat": cam.lat,
                    "lng": cam.lng,
                    "heading_deg": cam.heading_deg,
                    "source": cam.source,
                    "last_fps": evt.fps_estimate if evt else 0.0,
                    "last_inference_ms": evt.inference_ms if evt else 0.0,
                    "active_tracks": len(evt.detections) if evt else 0,
                    "severity": evt.severity if evt else "INFO",
                }
            )
        return rows

    @app.get("/api/v1/detections/recent", response_model=list[FrameInferenceEvent])
    def recent_detections(limit: int = 30) -> list[FrameInferenceEvent]:
        return manager.get_recent_events(limit=max(1, min(100, limit)))

    @app.get("/api/v1/streams/{camera_id}/snapshot.jpg")
    def get_snapshot(camera_id: str) -> Response:
        cam = manager.get_camera(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Unknown camera {camera_id}")
        jpeg = manager.get_latest_jpeg(camera_id)
        if jpeg is None:
            src = SyntheticISRSource(cam)
            manager.process_and_record(cam, src.read(), frame_index=0)
            jpeg = manager.get_latest_jpeg(camera_id)
        assert jpeg is not None
        return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/streams/{camera_id}/mjpeg")
    def stream_mjpeg(camera_id: str) -> StreamingResponse:
        cam = manager.get_camera(camera_id)
        if cam is None:
            raise HTTPException(status_code=404, detail=f"Unknown camera {camera_id}")

        def frame_generator():
            while True:
                jpeg = manager.get_latest_jpeg(camera_id)
                if jpeg is not None:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                time.sleep(1.0 / max(1.0, cfg_settings.target_fps))

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.post("/api/v1/infer", response_model=FrameInferenceEvent)
    async def infer_image(
        file: Annotated[UploadFile, File(...)],
        camera_id: str = "CAM-DEL-01",
    ) -> FrameInferenceEvent:
        raw = await file.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image payload")
        event = manager.process_single_snapshot(camera_id, frame)
        FRAMES_PROCESSED.labels(camera_id=event.camera_id).inc()
        INFERENCE_LATENCY.observe(event.inference_ms / 1000.0)
        return event

    @app.get("/api/v1/benchmark")
    def run_live_benchmark(frames: int = 20) -> dict[str, object]:
        cam = manager.get_cameras()[0]
        src = SyntheticISRSource(cam)
        latencies: list[float] = []
        for idx in range(max(5, min(60, frames))):
            evt = manager.engine.process_frame(cam, src.read(), frame_index=idx)
            latencies.append(evt.inference_ms)
        arr = np.asarray(latencies, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        return {
            "frames_evaluated": len(latencies),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "mean_ms": round(mean_ms, 2),
            "throughput_fps": round(1000.0 / max(0.1, mean_ms), 1),
        }

    @app.get("/api/v1/models/summary")
    def model_artifacts_summary() -> dict[str, object]:
        root = Path(__file__).resolve().parents[3]
        artifacts_dir = root / "models" / "artifacts"
        curation_file = root / "data" / "generated" / "isr_yolo" / "curation_report.json"

        def _load_json(path: Path) -> object | None:
            if not path.exists():
                return None
            try:
                loaded: object = json.loads(path.read_text(encoding="utf-8"))
                return loaded
            except (OSError, json.JSONDecodeError):
                return None

        return {
            "classifier_metrics": _load_json(artifacts_dir / "classifier_metrics.json"),
            "quantization_benchmark": _load_json(artifacts_dir / "benchmark_report.json"),
            "detector_classes": _load_json(artifacts_dir / "detector_classes.json"),
            "curation_report": _load_json(curation_file),
            "detector_exists": (artifacts_dir / "argus_detector.onnx").exists(),
            "classifier_fp32_exists": (artifacts_dir / "argus_resnet18.onnx").exists(),
            "classifier_int8_exists": (artifacts_dir / "argus_resnet18_int8.onnx").exists(),
        }

    app.state.stream_manager = manager
    return app


app = create_app(start_background_streams=os.getenv("ARGUS_AUTOSTART", "true").lower() == "true")
