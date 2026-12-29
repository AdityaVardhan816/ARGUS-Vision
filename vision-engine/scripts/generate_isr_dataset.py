"""Generate a reproducible synthetic ISR dataset in COCO JSON format for training and CI."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

ISR_CATEGORIES = [
    {"id": 1, "name": "vehicle"},
    {"id": 2, "name": "truck_cargo"},
    {"id": 3, "name": "vessel"},
    {"id": 4, "name": "aircraft"},
    {"id": 5, "name": "uav_drone"},
    {"id": 6, "name": "person"},
]


def _draw_target(img: np.ndarray, cat_id: int, x: int, y: int, w: int, h: int, rng: random.Random) -> None:
    if cat_id == 1:  # vehicle
        cv2.rectangle(img, (x, y), (x + w, y + h), (205, 210, 220), -1)
        cv2.rectangle(img, (x + 4, y + 4), (x + w - 4, y + h // 2), (65, 85, 115), -1)
    elif cat_id == 2:  # truck_cargo
        cv2.rectangle(img, (x, y), (x + w, y + h), (85, 130, 92), -1)
        cv2.rectangle(img, (x + int(w * 0.7), y + 2), (x + w - 2, y + h - 2), (165, 175, 180), -1)
    elif cat_id == 3:  # vessel
        cv2.rectangle(img, (x, y + h // 3), (x + w, y + h), (225, 212, 196), -1)
        cv2.rectangle(img, (x + w // 3, y), (x + (2 * w) // 3, y + h // 2), (120, 140, 165), -1)
    elif cat_id == 4:  # aircraft
        cv2.rectangle(img, (x, y + h // 3), (x + w, y + (2 * h) // 3), (218, 224, 232), -1)
        cv2.rectangle(img, (x + w // 3, y), (x + (2 * w) // 3, y + h), (190, 200, 210), -1)
    elif cat_id == 5:  # uav_drone
        cx, cy = x + w // 2, y + h // 2
        cv2.line(img, (x, y), (x + w, y + h), (230, 240, 250), 2)
        cv2.line(img, (x + w, y), (x, y + h), (230, 240, 250), 2)
        cv2.circle(img, (cx, cy), max(3, min(w, h) // 4), (40, 50, 70), -1)
    else:  # person
        cx = x + w // 2
        cv2.circle(img, (cx, y + max(3, h // 5)), max(3, w // 4), (195, 180, 175), -1)
        cv2.rectangle(img, (x + w // 4, y + h // 3), (x + (3 * w) // 4, y + h), (90, 120, 175), -1)

    if rng.random() < 0.25:
        cv2.GaussianBlur(img[y : y + h, x : x + w], (3, 3), 0, dst=img[y : y + h, x : x + w])


def generate_dataset(out_dir: Path, *, num_images: int = 48, seed: int = 42) -> Path:
    """Write images and COCO annotations.json (with intentional dirty boxes to verify cleaning)."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    coco_images: list[dict[str, object]] = []
    coco_anns: list[dict[str, object]] = []
    ann_id = 1

    size_map = {
        1: (44, 28),
        2: (66, 36),
        3: (64, 34),
        4: (72, 34),
        5: (28, 24),
        6: (20, 42),
    }

    for img_idx in range(1, num_images + 1):
        w_img, h_img = 320, 320
        bg_val = rng.randint(42, 68)
        img = np.full((h_img, w_img, 3), (bg_val, bg_val + 4, bg_val + 2), dtype=np.uint8)
        noise = np_rng.integers(-6, 7, size=img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        n_objs = rng.randint(2, 4)
        placed: list[tuple[int, int, int, int]] = []
        for _ in range(n_objs):
            cat_id = rng.randint(1, 6)
            bw, bh = size_map[cat_id]
            x = rng.randint(12, w_img - bw - 12)
            y = rng.randint(12, h_img - bh - 12)
            # Avoid heavy overlap
            if any(abs(x - px) < bw and abs(y - py) < bh for px, py, _, _ in placed):
                continue
            placed.append((x, y, bw, bh))
            _draw_target(img, cat_id, x, y, bw, bh, rng)
            coco_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": cat_id,
                    "bbox": [float(x), float(y), float(bw), float(bh)],
                    "area": float(bw * bh),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        # Inject 1 degenerate tiny/out-of-bounds box on every 6th image for cleaning verification
        if img_idx % 6 == 0:
            coco_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": 1,
                    "bbox": [-10.0, 315.0, 3.0, 2.0],
                    "area": 6.0,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        fname = f"isr_{img_idx:04d}.jpg"
        cv2.imwrite(str(images_dir / fname), img, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        coco_images.append({"id": img_idx, "file_name": fname, "width": w_img, "height": h_img})

    ann_path = out_dir / "annotations.json"
    ann_path.write_text(
        json.dumps({"images": coco_images, "annotations": coco_anns, "categories": ISR_CATEGORIES}, indent=2),
        encoding="utf-8",
    )
    return ann_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data/generated/isr_coco"))
    ap.add_argument("--num-images", type=int, default=48)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    ann_path = generate_dataset(args.out_dir, num_images=args.num_images, seed=args.seed)
    print(f"Generated COCO ISR dataset: {ann_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
