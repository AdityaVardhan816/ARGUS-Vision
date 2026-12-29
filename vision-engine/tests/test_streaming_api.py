"""Integration tests for FastAPI stream snapshots, image inference upload, and Prometheus metrics."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from argus_vision.api.main import create_app
from argus_vision.config import CameraConfig, EngineSettings


def test_fastapi_inference_endpoints(sample_camera: CameraConfig, local_settings: EngineSettings) -> None:
    app = create_app(settings=local_settings, cameras=[sample_camera], start_background_streams=False)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_cams = client.get("/api/v1/cameras")
        assert r_cams.status_code == 200
        assert len(r_cams.json()) == 1

        r_snap = client.get(f"/api/v1/streams/{sample_camera.camera_id}/snapshot.jpg")
        assert r_snap.status_code == 200
        assert r_snap.headers["content-type"].startswith("image/jpeg")
        assert len(r_snap.content) > 1000

        # Upload synthetic target frame to /api/v1/infer
        img = np.full((360, 640, 3), 45, dtype=np.uint8)
        cv2.rectangle(img, (220, 150), (310, 220), (225, 225, 225), -1)
        ok, enc = cv2.imencode(".jpg", img)
        assert ok
        r_infer = client.post(
            f"/api/v1/infer?camera_id={sample_camera.camera_id}",
            files={"file": ("probe.jpg", enc.tobytes(), "image/jpeg")},
        )
        assert r_infer.status_code == 200
        body = r_infer.json()
        assert body["camera_id"] == sample_camera.camera_id
        assert len(body["detections"]) >= 1

        r_bench = client.get("/api/v1/benchmark?frames=6")
        assert r_bench.status_code == 200
        assert r_bench.json()["frames_evaluated"] == 6

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        assert "argus_frames_processed_total" in r_metrics.text
