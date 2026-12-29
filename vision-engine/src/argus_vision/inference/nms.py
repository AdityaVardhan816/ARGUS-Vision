"""Vectorized NumPy Non-Maximum Suppression and letterbox coordinate rescaling."""

from __future__ import annotations

import numpy as np


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = np.split(boxes_a[:, None, :], 4, axis=2)
    bx1, by1, bx2, by2 = np.split(boxes_b[None, :, :], 4, axis=2)

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = np.maximum(1e-6, area_a + area_b - inter)
    iou: np.ndarray = np.asarray((inter / union).squeeze(-1), dtype=np.float32)
    return iou


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
    """Perform greedy Non-Maximum Suppression returning kept indices sorted by score."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        iou = inter / union
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


def scale_boxes_from_letterbox(
    boxes_xyxy: np.ndarray,
    *,
    scale: float,
    pad_left: int,
    pad_top: int,
    orig_width: int,
    orig_height: int,
) -> np.ndarray:
    """Project letterboxed xyxy boxes back into original image pixel coordinates."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy
    out = boxes_xyxy.copy().astype(np.float32)
    out[:, [0, 2]] = (out[:, [0, 2]] - float(pad_left)) / max(1e-6, scale)
    out[:, [1, 3]] = (out[:, [1, 3]] - float(pad_top)) / max(1e-6, scale)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(orig_width))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(orig_height))
    return out
