"""Typed runtime configuration loaded from YAML and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CameraConfig:
    """Configuration for a single ISR/CCTV camera sensor and its planar geo-projection."""

    camera_id: str
    name: str
    sector: str
    lat: float
    lng: float
    heading_deg: float
    source: str
    width: int = 640
    height: int = 360
    homography_src: list[list[float]] = field(default_factory=list)
    homography_dst: list[list[float]] = field(default_factory=list)
    geofence_polygon: list[list[float]] = field(default_factory=list)


@dataclass(frozen=True)
class EngineSettings:
    """Global vision engine settings."""

    env: str = "local"
    kafka_enabled: bool = False
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_detections_topic: str = "argus.detections"
    kafka_alerts_topic: str = "argus.alerts"
    control_plane_url: str = "http://127.0.0.1:4100"
    detector_onnx_path: str = "models/artifacts/argus_detector.onnx"
    classifier_onnx_path: str = "models/artifacts/argus_resnet18.onnx"
    classifier_classes_path: str = "models/artifacts/classes.json"
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    target_fps: float = 12.0
    use_clahe: bool = True


def load_cameras(config_path: str | Path) -> list[CameraConfig]:
    """Load camera sensor definitions from a YAML config file."""
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cameras_raw = raw.get("cameras", [])
    return [
        CameraConfig(
            camera_id=str(item["camera_id"]),
            name=str(item["name"]),
            sector=str(item.get("sector", "DEFAULT")),
            lat=float(item["lat"]),
            lng=float(item["lng"]),
            heading_deg=float(item.get("heading_deg", 0.0)),
            source=str(item["source"]),
            width=int(item.get("width", 640)),
            height=int(item.get("height", 360)),
            homography_src=list(item.get("homography_src", [])),
            homography_dst=list(item.get("homography_dst", [])),
            geofence_polygon=list(item.get("geofence_polygon", [])),
        )
        for item in cameras_raw
    ]


def load_settings() -> EngineSettings:
    """Build runtime settings from environment variables with safe local defaults."""
    return EngineSettings(
        env=os.getenv("ARGUS_ENV", "local"),
        kafka_enabled=os.getenv("KAFKA_ENABLED", "false").lower() in {"1", "true", "yes"},
        kafka_bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        kafka_detections_topic=os.getenv("KAFKA_DETECTIONS_TOPIC", "argus.detections"),
        kafka_alerts_topic=os.getenv("KAFKA_ALERTS_TOPIC", "argus.alerts"),
        control_plane_url=os.getenv("CONTROL_PLANE_URL", "http://127.0.0.1:4100"),
        detector_onnx_path=os.getenv("DETECTOR_ONNX_PATH", "models/artifacts/argus_detector.onnx"),
        classifier_onnx_path=os.getenv("CLASSIFIER_ONNX_PATH", "models/artifacts/argus_resnet18.onnx"),
        classifier_classes_path=os.getenv("CLASSIFIER_CLASSES_PATH", "models/artifacts/classes.json"),
        conf_threshold=float(os.getenv("CONF_THRESHOLD", "0.35")),
        iou_threshold=float(os.getenv("IOU_THRESHOLD", "0.45")),
        target_fps=float(os.getenv("TARGET_FPS", "12.0")),
        use_clahe=os.getenv("USE_CLAHE", "true").lower() in {"1", "true", "yes"},
    )
