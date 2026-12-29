"""Clean COCO annotations, convert to YOLO dataset layout + data.yaml, and crop ImageFolder chips."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml
from PIL import Image


@dataclass(frozen=True)
class PrepSummary:
    total_images: int
    train_images: int
    val_images: int
    raw_annotations: int
    kept_annotations: int
    dropped_invalid: int
    cropped_chips: int
    classes: list[str]


def _clamp_box(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> tuple[float, float, float, float] | None:
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(w) and math.isfinite(h)):
        return None
    if w <= 0 or h <= 0:
        return None
    x1 = max(0.0, min(float(img_w - 1), x))
    y1 = max(0.0, min(float(img_h - 1), y))
    x2 = max(0.0, min(float(img_w), x + w))
    y2 = max(0.0, min(float(img_h), y + h))
    cw = x2 - x1
    ch = y2 - y1
    # Drop degenerate / sub-8px corrupted labels
    if cw < 8.0 or ch < 8.0 or (cw * ch) < 64.0:
        return None
    return (x1, y1, x2, y2)


def prepare_coco_datasets(
    *,
    coco_json: Path,
    images_dir: Path,
    yolo_out: Path,
    classifier_out: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> PrepSummary:
    """Validate COCO boxes, export clean YOLO splits, and extract ResNet classification crops."""
    coco = json.loads(coco_json.read_text(encoding="utf-8"))
    images = {int(im["id"]): im for im in coco.get("images", [])}
    categories = sorted(coco.get("categories", []), key=lambda c: int(c["id"]))
    cat_id_to_idx = {int(cat["id"]): idx for idx, cat in enumerate(categories)}
    class_names = [str(cat["name"]) for cat in categories]

    anns_by_image: dict[int, list[dict[str, object]]] = {img_id: [] for img_id in images}
    raw_count = 0
    for ann in coco.get("annotations", []):
        raw_count += 1
        img_id = int(ann["image_id"])
        if img_id in anns_by_image:
            anns_by_image[img_id].append(ann)

    img_ids = sorted(images.keys())
    rng = random.Random(seed)
    rng.shuffle(img_ids)
    n_val = max(1, int(round(len(img_ids) * val_ratio))) if len(img_ids) > 1 else 0
    val_ids = set(img_ids[:n_val])

    for split in ("train", "val"):
        (yolo_out / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_out / "labels" / split).mkdir(parents=True, exist_ok=True)

    kept_count = 0
    dropped_count = 0
    chip_count = 0

    for img_id in img_ids:
        im_meta = images[img_id]
        src_path = images_dir / str(im_meta["file_name"])
        if not src_path.exists():
            continue

        split = "val" if img_id in val_ids else "train"
        with Image.open(src_path) as pil_im:
            pil_rgb = pil_im.convert("RGB")
            img_w, img_h = pil_rgb.size

            yolo_lines: list[str] = []
            seen_boxes: set[tuple[int, int, int, int, int]] = set()

            for ann in anns_by_image.get(img_id, []):
                cat_id = int(ann["category_id"])
                if cat_id not in cat_id_to_idx:
                    dropped_count += 1
                    continue
                bbox = ann.get("bbox")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    dropped_count += 1
                    continue

                clamped = _clamp_box(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]), img_w, img_h)
                if clamped is None:
                    dropped_count += 1
                    continue

                x1, y1, x2, y2 = clamped
                cls_idx = cat_id_to_idx[cat_id]
                dedup_key = (cls_idx, int(x1), int(y1), int(x2), int(y2))
                if dedup_key in seen_boxes:
                    dropped_count += 1
                    continue
                seen_boxes.add(dedup_key)

                cx = ((x1 + x2) * 0.5) / float(img_w)
                cy = ((y1 + y2) * 0.5) / float(img_h)
                bw = (x2 - x1) / float(img_w)
                bh = (y2 - y1) / float(img_h)
                yolo_lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                kept_count += 1

                # Save padded ROI chip for ResNet-18 training
                pad = 4
                crop = pil_rgb.crop(
                    (
                        max(0, int(x1) - pad),
                        max(0, int(y1) - pad),
                        min(img_w, int(x2) + pad),
                        min(img_h, int(y2) + pad),
                    )
                )
                chip_dir = classifier_out / split / class_names[cls_idx]
                chip_dir.mkdir(parents=True, exist_ok=True)
                chip_name = f"{Path(str(im_meta['file_name'])).stem}_ann{ann['id']}.jpg"
                crop.save(chip_dir / chip_name, quality=94)
                chip_count += 1

        dst_img = yolo_out / "images" / split / Path(str(im_meta["file_name"])).name
        shutil.copy2(src_path, dst_img)
        lbl_path = yolo_out / "labels" / split / f"{Path(str(im_meta['file_name'])).stem}.txt"
        lbl_path.write_text("\n".join(yolo_lines), encoding="utf-8")

    data_yaml = {
        "path": str(yolo_out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": class_names,
    }
    (yolo_out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    summary = PrepSummary(
        total_images=len(img_ids),
        train_images=len(img_ids) - len(val_ids),
        val_images=len(val_ids),
        raw_annotations=raw_count,
        kept_annotations=kept_count,
        dropped_invalid=dropped_count,
        cropped_chips=chip_count,
        classes=class_names,
    )
    (yolo_out / "prep_summary.json").write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-json", type=Path, default=Path("data/generated/isr_coco/annotations.json"))
    ap.add_argument("--images-dir", type=Path, default=Path("data/generated/isr_coco/images"))
    ap.add_argument("--yolo-out", type=Path, default=Path("data/generated/isr_yolo"))
    ap.add_argument("--classifier-out", type=Path, default=Path("data/generated/isr_chips"))
    ap.add_argument("--val-ratio", type=float, default=0.2)
    args = ap.parse_args()

    summary = prepare_coco_datasets(
        coco_json=args.coco_json,
        images_dir=args.images_dir,
        yolo_out=args.yolo_out,
        classifier_out=args.classifier_out,
        val_ratio=args.val_ratio,
    )
    print(json.dumps(asdict(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
