"""Multi-feed streaming ingestion, Kafka publishing, and MJPEG frame rendering."""

from argus_vision.streaming.feed_source import (
    FrameSource,
    OpenCVVideoSource,
    SyntheticISRSource,
    create_frame_source,
)
from argus_vision.streaming.kafka_bus import TelemetryPublisher
from argus_vision.streaming.pipeline import MultiFeedStreamManager

__all__ = [
    "FrameSource",
    "MultiFeedStreamManager",
    "OpenCVVideoSource",
    "SyntheticISRSource",
    "TelemetryPublisher",
    "create_frame_source",
]
