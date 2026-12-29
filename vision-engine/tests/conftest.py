"""Pytest fixtures for ARGUS-Vision tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (str(SRC), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from argus_vision.config import CameraConfig, EngineSettings  # noqa: E402


@pytest.fixture
def sample_camera() -> CameraConfig:
    return CameraConfig(
        camera_id="CAM-TEST-01",
        name="Test Perimeter",
        sector="TEST-SECTOR",
        lat=28.7041,
        lng=77.1025,
        heading_deg=0.0,
        source="synthetic://drone_corridor",
        width=640,
        height=360,
        homography_src=[[0, 360], [640, 360], [640, 120], [0, 120]],
        homography_dst=[[28.7036, 77.1019], [28.7036, 77.1031], [28.7052, 77.1034], [28.7052, 77.1016]],
        geofence_polygon=[[28.7045, 77.1021], [28.7051, 77.1021], [28.7051, 77.1030], [28.7045, 77.1030]],
    )


@pytest.fixture
def local_settings() -> EngineSettings:
    return EngineSettings(
        env="test",
        kafka_enabled=False,
        detector_onnx_path="nonexistent_detector.onnx",
        classifier_onnx_path="nonexistent_classifier.onnx",
    )
