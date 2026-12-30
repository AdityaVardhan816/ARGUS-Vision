"""Video stream source abstraction supporting RTSP/webcam/MP4 and deterministic ISR feeds."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np

from argus_vision.config import CameraConfig


class FrameSource(Protocol):
    """Protocol for pulling frames from a live or simulated ISR camera."""

    def read(self) -> np.ndarray | None: ...
    def release(self) -> None: ...


class OpenCVVideoSource:
    """Wrapper over OpenCV VideoCapture for RTSP streams, webcams, or local video files."""

    def __init__(self, source: str | int, width: int = 640, height: int = 360) -> None:
        src_val: str | int = int(source) if isinstance(source, str) and source.isdigit() else source
        self._cap = cv2.VideoCapture(src_val)
        self._width = width
        self._height = height

    def read(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        if frame.shape[1] != self._width or frame.shape[0] != self._height:
            frame = cv2.resize(frame, (self._width, self._height))
        return frame

    def release(self) -> None:
        self._cap.release()


class SyntheticISRSource:
    """Deterministic multi-target ISR video stream generator for offline & CI execution."""

    def __init__(self, camera: CameraConfig) -> None:
        self._cam = camera
        self._w = camera.width
        self._h = camera.height
        self._step = 0
        self._scenario = camera.source.replace("synthetic://", "").strip() or "highway_convoy"
        self._base = self._build_background()

    def _build_background(self) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(self._cam.camera_id)) % (2**31))
        img = np.zeros((self._h, self._w, 3), dtype=np.uint8)

        if self._scenario == "harbor_channel":
            img[:] = (58, 42, 24)
            # Subtle wave bands + pier edge
            for y in range(0, self._h, 18):
                cv2.line(img, (0, y), (self._w, y), (68, 49, 29), 1)
            cv2.rectangle(img, (0, 0), (self._w, 84), (48, 52, 56), -1)
        elif self._scenario == "airstrip_apron":
            img[:] = (52, 56, 54)
            cv2.rectangle(img, (0, 140), (self._w, 290), (66, 68, 70), -1)
            for x in range(20, self._w, 60):
                cv2.rectangle(img, (x, 212), (x + 32, 218), (150, 155, 160), -1)
        elif self._scenario == "drone_corridor":
            img[:] = (66, 54, 44)
            cv2.rectangle(img, (0, 220), (self._w, self._h), (46, 58, 46), -1)
            cv2.ellipse(img, (320, 285), (70, 24), 0, 0, 360, (92, 95, 98), 2)
        else:  # highway_convoy
            img[:] = (45, 56, 44)
            cv2.rectangle(img, (0, 155), (self._w, 285), (62, 64, 68), -1)
            for x in range(10, self._w, 55):
                cv2.rectangle(img, (x, 218), (x + 28, 222), (140, 145, 150), -1)

        noise = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
        cleaned = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return cast(np.ndarray, cleaned)

    def read(self) -> np.ndarray:
        frame = self._base.copy()
        t = self._step * 0.08
        self._step += 1

        # Draw restricted geofence perimeter indicator inside frame
        cv2.rectangle(frame, (170, 125), (470, 265), (38, 60, 100), 1)

        if self._scenario == "harbor_channel":
            x1 = int((self._step * 4) % (self._w + 80)) - 60
            cv2.rectangle(frame, (x1, 168), (x1 + 66, 206), (225, 210, 195), -1)
            cv2.rectangle(frame, (x1 + 18, 174), (x1 + 42, 194), (110, 130, 155), -1)
            x2 = int(self._w - ((self._step * 3) % (self._w + 60)))
            cv2.rectangle(frame, (x2, 240), (x2 + 44, 272), (195, 185, 170), -1)
        elif self._scenario == "airstrip_apron":
            ax = int(120 + 180 * (0.5 + 0.5 * math.sin(t * 0.6)))
            cv2.rectangle(frame, (ax, 170), (ax + 78, 206), (215, 220, 225), -1)
            tx = int((self._step * 5) % (self._w + 60)) - 40
            cv2.rectangle(frame, (tx, 236), (tx + 54, 266), (85, 145, 95), -1)
        elif self._scenario == "drone_corridor":
            dx = int(320 + 170 * math.cos(t * 0.9))
            dy = int(155 + 45 * math.sin(t * 1.4))
            cv2.rectangle(frame, (dx - 16, dy - 14), (dx + 16, dy + 14), (220, 235, 245), -1)
            cv2.circle(frame, (dx, dy), 5, (30, 35, 45), -1)
            vx = int((self._step * 4) % (self._w + 50)) - 40
            cv2.rectangle(frame, (vx, 250), (vx + 46, 280), (165, 170, 178), -1)
        else:
            cx1 = int((self._step * 6) % (self._w + 60)) - 50
            cv2.rectangle(frame, (cx1, 176), (cx1 + 48, 208), (210, 215, 225), -1)
            cx2 = int((self._step * 4 + 220) % (self._w + 70)) - 60
            cv2.rectangle(frame, (cx2, 232), (cx2 + 68, 268), (90, 130, 95), -1)

        return frame

    def release(self) -> None:
        return None


class ImageSequenceSource:
    """Streams real surveillance frames from a folder (falling back to synthetic if unavailable)."""

    def __init__(self, directory: str | Path, camera: CameraConfig) -> None:
        self._dir = Path(directory)
        self._w = camera.width
        self._h = camera.height
        self._idx = 0
        self._frames: list[np.ndarray] = []
        self._fallback: SyntheticISRSource | None = None

        if self._dir.exists() and self._dir.is_dir():
            candidates = sorted(
                p for p in self._dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            )
            for img_path in candidates:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                if img.shape[1] != self._w or img.shape[0] != self._h:
                    img = cv2.resize(img, (self._w, self._h), interpolation=cv2.INTER_AREA)
                self._frames.append(img)

        if not self._frames:
            self._fallback = SyntheticISRSource(camera)

    def read(self) -> np.ndarray | None:
        if self._fallback is not None:
            return self._fallback.read()
        frame = self._frames[self._idx % len(self._frames)].copy()
        self._idx += 1
        return frame

    def release(self) -> None:
        self._frames.clear()


def create_frame_source(camera: CameraConfig) -> FrameSource:
    """Instantiate a directory image sequence, synthetic ISR stream, or OpenCV video source."""
    if camera.source.startswith("directory://"):
        folder = camera.source.removeprefix("directory://").strip()
        return ImageSequenceSource(folder, camera)
    if camera.source.startswith("synthetic://"):
        return SyntheticISRSource(camera)
    return OpenCVVideoSource(camera.source, width=camera.width, height=camera.height)
