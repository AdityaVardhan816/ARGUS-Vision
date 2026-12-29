"""Event bus publishing CV detections and alerts to Apache Kafka and/or Control Plane HTTP."""

from __future__ import annotations

import json
import logging

import httpx

from argus_vision.config import EngineSettings
from argus_vision.schemas import FrameInferenceEvent

try:
    from kafka import KafkaProducer

    HAS_KAFKA = True
except ImportError:
    HAS_KAFKA = False

logger = logging.getLogger(__name__)


class TelemetryPublisher:
    """Publishes frame telemetry to Apache Kafka with automatic HTTP fallback to NestJS."""

    def __init__(self, settings: EngineSettings) -> None:
        self._settings = settings
        self._producer = None
        self._http = httpx.Client(timeout=1.5)
        self.published_kafka = 0
        self.published_http = 0
        self.failures = 0

        if settings.kafka_enabled and HAS_KAFKA:
            try:
                self._producer = KafkaProducer(
                    bootstrap_servers=settings.kafka_bootstrap_servers.split(","),
                    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                    acks="all",
                    retries=2,
                    request_timeout_ms=3000,
                )
                logger.info("Connected KafkaProducer to %s", settings.kafka_bootstrap_servers)
            except Exception as exc:
                logger.warning("Kafka unavailable (%s); continuing with HTTP bridge", exc)
                self._producer = None

    def publish(self, event: FrameInferenceEvent) -> None:
        """Emit detection telemetry and high-priority alert topics."""
        payload = event.model_dump()

        if self._producer is not None:
            try:
                self._producer.send(
                    self._settings.kafka_detections_topic,
                    key=event.camera_id.encode("utf-8"),
                    value=payload,
                )
                if event.alert_triggered:
                    self._producer.send(
                        self._settings.kafka_alerts_topic,
                        key=event.camera_id.encode("utf-8"),
                        value=payload,
                    )
                self.published_kafka += 1
            except Exception as exc:
                logger.warning("Kafka publish error: %s", exc)
                self.failures += 1

        # Also forward to NestJS Control Plane when running in HTTP-bridge mode (or no Kafka)
        if not self._settings.kafka_enabled or self._producer is None:
            try:
                resp = self._http.post(
                    f"{self._settings.control_plane_url.rstrip('/')}/api/v1/events/ingest",
                    json=payload,
                )
                if resp.status_code < 300:
                    self.published_http += 1
                else:
                    self.failures += 1
            except Exception:
                self.failures += 1

    def close(self) -> None:
        if self._producer is not None:
            try:
                self._producer.flush(timeout=2.0)
                self._producer.close(timeout=2.0)
            except Exception:
                pass
        self._http.close()
