"""OpenCV frame preprocessing: letterbox scaling, CLAHE enhancement, and tensor normalization."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


@dataclass(frozen=True)
class LetterboxResult:
    """Letterboxed frame paired with affine parameters to invert coordinates back to source space."""

    image_bgr: np.ndarray
    scale: float
    pad_left: int
    pad_top: int


def compute_blur_score(frame_bgr: np.ndarray) -> float:
    """Return Laplacian variance as a fast frame sharpness score."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def enhance_low_light_clahe(frame_bgr: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply CLAHE on the L-channel in LAB space to stabilize low-light CCTV frames."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def letterbox_image(
    frame_bgr: np.ndarray,
    target_size: tuple[int, int] = (320, 320),
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> LetterboxResult:
    """Resize preserving aspect ratio with symmetric padding for YOLO-style detectors."""
    src_h, src_w = frame_bgr.shape[:2]
    dst_w, dst_h = int(target_size[0]), int(target_size[1])
    if src_h <= 0 or src_w <= 0:
        raise ValueError("Input frame dimensions must be positive")

    scale = min(dst_w / src_w, dst_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = dst_w - new_w
    pad_h = dst_h - new_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    bordered = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=pad_color,
    )
    return LetterboxResult(
        image_bgr=bordered,
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
    )


def prepare_detector_tensor(
    frame_bgr: np.ndarray,
    input_size: tuple[int, int] = (320, 320),
) -> tuple[np.ndarray, LetterboxResult]:
    """Convert BGR frame into a contiguous NCHW float32 tensor in [0, 1]."""
    lb = letterbox_image(frame_bgr, target_size=input_size)
    rgb = cv2.cvtColor(lb.image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    nchw = np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)
    return nchw, lb


def prepare_classifier_crop(
    frame_bgr: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    input_size: int = 128,
) -> np.ndarray | None:
    """Crop an ROI safely and normalize into ImageNet CHW float32 tensor for ResNet inference."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(np.floor(bbox_xyxy[0]))))
    y1 = max(0, min(h - 1, int(np.floor(bbox_xyxy[1]))))
    x2 = max(1, min(w, int(np.ceil(bbox_xyxy[2]))))
    y2 = max(1, min(h, int(np.ceil(bbox_xyxy[3]))))
    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame_bgr[y1:y2, x1:x2]
    resized = cv2.resize(crop, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normed = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normed, (2, 0, 1))
    return np.ascontiguousarray(chw, dtype=np.float32)
