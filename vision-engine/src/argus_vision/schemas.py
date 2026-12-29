"""Pydantic and dataclass schemas shared across vision inference, tracking, and telemetry."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SeverityLevel = Literal["INFO", "MEDIUM", "HIGH", "CRITICAL"]


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box in [x1, y1, x2, y2] order."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def bottom_center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, self.y2)


class GeoPoint(BaseModel):
    """Projected geographic coordinate and geofence status."""

    lat: float
    lng: float
    in_restricted_zone: bool = False


class TrackedDetection(BaseModel):
    """Single tracked, classified, and geo-pinned target in a frame."""

    track_id: int
    label: str
    attribute_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    attribute_confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    velocity_px_s: tuple[float, float] = (0.0, 0.0)
    geo: GeoPoint
    severity: SeverityLevel = "INFO"


class FrameInferenceEvent(BaseModel):
    """Telemetry payload published per processed camera frame to Kafka and Control Plane."""

    event_id: str
    camera_id: str
    camera_name: str
    sector: str
    frame_index: int
    timestamp_utc: str
    inference_ms: float
    detect_ms: float
    classify_ms: float
    track_ms: float
    fps_estimate: float
    blur_score: float
    detections: list[TrackedDetection] = Field(default_factory=list)
    alert_triggered: bool = False
    alert_reason: str | None = None
    severity: SeverityLevel = "INFO"
