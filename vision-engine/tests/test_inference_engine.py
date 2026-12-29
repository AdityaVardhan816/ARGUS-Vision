"""Tests for two-stage ArgusInferenceEngine and restricted geofence alert escalation."""

from __future__ import annotations

import numpy as np

from argus_vision.config import CameraConfig, EngineSettings
from argus_vision.inference.detector import RawDetection
from argus_vision.inference.engine import ArgusInferenceEngine


class _StubUavDetector:
    def detect(self, frame_bgr: np.ndarray) -> list[RawDetection]:
        return [
            # Bottom center (320, 175) maps inside the sample_camera restricted zone
            RawDetection(bbox_xyxy=(300.0, 145.0, 340.0, 175.0), label="uav_drone", confidence=0.93),
        ]


def test_engine_triggers_critical_alert_for_uav_in_geofence(
    sample_camera: CameraConfig,
    local_settings: EngineSettings,
) -> None:
    engine = ArgusInferenceEngine(
        settings=local_settings,
        cameras=[sample_camera],
        detector=_StubUavDetector(),
    )
    frame = np.full((360, 640, 3), 50, dtype=np.uint8)
    event = engine.process_frame(sample_camera, frame, frame_index=0)

    assert event.camera_id == sample_camera.camera_id
    assert len(event.detections) == 1
    det = event.detections[0]
    assert det.track_id == 1
    assert det.geo.in_restricted_zone is True
    assert det.severity == "CRITICAL"
    assert event.alert_triggered is True
    assert event.severity == "CRITICAL"
    assert "Restricted zone aerial intrusion" in (event.alert_reason or "")
