"""Download and clean real Kaggle & VisDrone ISR surveillance datasets into YOLO + ImageFolder splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import requests
import yaml
from PIL import Image, UnidentifiedImageError

CANONICAL_CLASSES: list[str] = [
    "person",
    "tactical_vehicle",
    "truck_cargo",
    "two_wheeler",
    "uav_drone",
    "vehicle",
]
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CANONICAL_CLASSES)}

ROAD_VEHICLE_MAP: dict[str, str] = {
    "army vehicle": "tactical_vehicle",
    "policecar": "tactical_vehicle",
    "ambulance": "tactical_vehicle",
    "truck": "truck_cargo",
    "pickup": "truck_cargo",
    "bus": "truck_cargo",
    "minibus": "truck_cargo",
    "garbagevan": "truck_cargo",
    "car": "vehicle",
    "suv": "vehicle",
    "taxi": "vehicle",
    "minivan": "vehicle",
    "van": "vehicle",
    "human hauler": "vehicle",
    "motorbike": "two_wheeler",
    "scooter": "two_wheeler",
    "auto rickshaw": "two_wheeler",
    "bicycle": "two_wheeler",
    "rickshaw": "two_wheeler",
    "three wheelers -cng-": "two_wheeler",
}

VISDRONE_MAP: dict[int, str] = {
    1: "person",
    2: "person",
    3: "two_wheeler",
    4: "vehicle",
    5: "vehicle",
    6: "truck_cargo",
    7: "two_wheeler",
    8: "two_wheeler",
    9: "truck_cargo",
    10: "two_wheeler",
}

DATASET_SPECS: list[dict[str, str]] = [
    {
        "key": "kaggle_road_vehicles",
        "url": "https://www.kaggle.com/api/v1/datasets/download/ashfakyeafi/road-vehicle-images-dataset",
        "zip_name": "kaggle_road_vehicles.zip",
    },
    {
        "key": "kaggle_drone_uav",
        "url": "https://www.kaggle.com/api/v1/datasets/download/sshikamaru/drone-yolo-detection",
        "zip_name": "kaggle_drone_uav.zip",
    },
    {
        "key": "visdrone_val",
        "url": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip",
        "zip_name": "visdrone_val.zip",
    },
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class BoxRecord:
    """Cleaned pixel-coordinate bounding box mapped to canonical ARGUS taxonomy."""

    class_name: str
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class AnnotatedImage:
    """Single verified source image and its cleaned bounding boxes."""

    source_dataset: str
    image_path: Path
    width: int
    height: int
    boxes: list[BoxRecord]


def download_and_extract(
    *,
    url: str,
    dest_dir: Path,
    zip_path: Path,
    keep_zip: bool = False,
) -> Path:
    """Stream-download a public dataset zip and unpack it idempotently."""
    marker = dest_dir / ".extracted_ok"
    if marker.exists() and any(dest_dir.iterdir()):
        print(f"[cache hit] {dest_dir}")
        return dest_dir

    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    if not zip_path.exists():
        print(f"[downloading] {url} -> {zip_path.name}")
        with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length", 0) or 0)
            downloaded = 0
            last_pct = -1
            with zip_path.open("wb") as handle:
                for chunk in resp.iter_content(chunk_size=1024 * 512):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int((downloaded * 100) / total)
                        if pct >= last_pct + 15:
                            print(f"  {zip_path.name}: {pct}% ({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB)")
                            last_pct = pct

    print(f"[extracting] {zip_path.name} -> {dest_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    marker.write_text("ok\n", encoding="utf-8")

    if not keep_zip and zip_path.exists():
        zip_path.unlink()
    return dest_dir


def _sanitize_xyxy(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
    *,
    min_side: float = 8.0,
) -> tuple[float, float, float, float] | None:
    cx1 = max(0.0, min(float(width - 1), x1))
    cy1 = max(0.0, min(float(height - 1), y1))
    cx2 = max(0.0, min(float(width), x2))
    cy2 = max(0.0, min(float(height), y2))
    bw = cx2 - cx1
    bh = cy2 - cy1
    if bw < min_side or bh < min_side:
        return None
    if (bw * bh) < (min_side * min_side):
        return None
    return (cx1, cy1, cx2, cy2)


def _read_image_size(img_path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(img_path) as im:
            w, h = im.size
    except (UnidentifiedImageError, OSError, ValueError):
        return None
    if w < 32 or h < 32:
        return None
    return w, h


def _dedup_key(img_path: Path) -> str:
    """Stable filename prefix hash so duplicate Roboflow augmentations/names never collide."""
    return hashlib.sha1(str(img_path).encode("utf-8")).hexdigest()[:10]


def parse_kaggle_road_vehicles(root_dir: Path, stats: dict[str, int]) -> list[AnnotatedImage]:
    """Parse Kaggle ashfakyeafi/road-vehicle-images-dataset YOLO directories."""
    yaml_files = list(root_dir.rglob("*.yaml")) + list(root_dir.rglob("*.yml"))
    raw_names: list[str] = []
    for yml in yaml_files:
        parsed = yaml.safe_load(yml.read_text(encoding="utf-8", errors="ignore")) or {}
        names = parsed.get("names")
        if isinstance(names, list) and names:
            raw_names = [str(n).strip().lower() for n in names]
            break
        if isinstance(names, dict) and names:
            raw_names = [str(names[k]).strip().lower() for k in sorted(names.keys(), key=lambda x: int(x))]
            break

    records: list[AnnotatedImage] = []
    seen_stems: set[str] = set()

    for img_path in sorted(root_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        # Deduplicate augmented Roboflow repeats sharing prefix before `.rf.`
        base_stem = img_path.stem.split(".rf.")[0]
        if base_stem in seen_stems:
            stats["skipped_duplicate"] += 1
            continue

        # Locate paired label file (`images/x.jpg` -> `labels/x.txt` or adjacent `.txt`)
        lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            lbl_path = img_path.with_suffix(".txt")
        if not lbl_path.exists():
            stats["dropped_missing_label"] += 1
            continue

        txt = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not txt:
            stats["dropped_empty_label"] += 1
            continue

        dims = _read_image_size(img_path)
        if dims is None:
            stats["dropped_corrupt_image"] += 1
            continue
        w, h = dims

        boxes: list[BoxRecord] = []
        for line in txt.splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                stats["dropped_invalid_box"] += 1
                continue
            try:
                cls_raw = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])
            except ValueError:
                stats["dropped_invalid_box"] += 1
                continue
            if cls_raw < 0 or cls_raw >= len(raw_names):
                stats["dropped_unmapped_class"] += 1
                continue
            canon = ROAD_VEHICLE_MAP.get(raw_names[cls_raw])
            if canon is None:
                stats["dropped_unmapped_class"] += 1
                continue

            x1 = (cx - bw * 0.5) * w
            y1 = (cy - bh * 0.5) * h
            x2 = (cx + bw * 0.5) * w
            y2 = (cy + bh * 0.5) * h
            clean = _sanitize_xyxy(x1, y1, x2, y2, w, h, min_side=10.0)
            if clean is None:
                stats["dropped_invalid_box"] += 1
                continue
            boxes.append(
                BoxRecord(
                    class_name=canon,
                    class_id=CLASS_TO_ID[canon],
                    x1=clean[0],
                    y1=clean[1],
                    x2=clean[2],
                    y2=clean[3],
                )
            )

        if boxes:
            seen_stems.add(base_stem)
            records.append(AnnotatedImage("kaggle_road_vehicles", img_path, w, h, boxes))
        else:
            stats["dropped_empty_label"] += 1

    return records


def parse_kaggle_drone_uav(root_dir: Path, stats: dict[str, int]) -> list[AnnotatedImage]:
    """Parse Kaggle sshikamaru/drone-yolo-detection frames and YOLO bounding boxes."""
    records: list[AnnotatedImage] = []
    for img_path in sorted(root_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_path = img_path.with_suffix(".txt")
        if not lbl_path.exists():
            stats["dropped_missing_label"] += 1
            continue
        txt = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not txt:
            stats["dropped_empty_label"] += 1
            continue

        dims = _read_image_size(img_path)
        if dims is None:
            stats["dropped_corrupt_image"] += 1
            continue
        w, h = dims

        boxes: list[BoxRecord] = []
        for line in txt.splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                stats["dropped_invalid_box"] += 1
                continue
            try:
                cx, cy, bw, bh = map(float, parts[1:5])
            except ValueError:
                stats["dropped_invalid_box"] += 1
                continue
            x1 = (cx - bw * 0.5) * w
            y1 = (cy - bh * 0.5) * h
            x2 = (cx + bw * 0.5) * w
            y2 = (cy + bh * 0.5) * h
            clean = _sanitize_xyxy(x1, y1, x2, y2, w, h, min_side=8.0)
            if clean is None:
                stats["dropped_invalid_box"] += 1
                continue
            boxes.append(
                BoxRecord(
                    class_name="uav_drone",
                    class_id=CLASS_TO_ID["uav_drone"],
                    x1=clean[0],
                    y1=clean[1],
                    x2=clean[2],
                    y2=clean[3],
                )
            )
        if boxes:
            records.append(AnnotatedImage("kaggle_drone_uav", img_path, w, h, boxes))
        else:
            stats["dropped_empty_label"] += 1
    return records


def parse_visdrone_val(root_dir: Path, stats: dict[str, int]) -> list[AnnotatedImage]:
    """Parse VisDrone2019-DET-val annotations into canonical ISR bounding boxes."""
    ann_dirs = [p for p in root_dir.rglob("annotations") if p.is_dir()]
    if not ann_dirs:
        return []
    ann_dir = ann_dirs[0]
    img_dir = ann_dir.parent / "images"
    if not img_dir.exists():
        return []

    records: list[AnnotatedImage] = []
    for ann_path in sorted(ann_dir.glob("*.txt")):
        img_path = img_dir / f"{ann_path.stem}.jpg"
        if not img_path.exists():
            stats["dropped_missing_label"] += 1
            continue
        dims = _read_image_size(img_path)
        if dims is None:
            stats["dropped_corrupt_image"] += 1
            continue
        w, h = dims

        boxes: list[BoxRecord] = []
        for raw_line in ann_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            cols = [c.strip() for c in raw_line.split(",")]
            if len(cols) < 8:
                continue
            if cols[4] == "0":
                stats["dropped_visdrone_ignored"] += 1
                continue
            try:
                bx, by, bw, bh = map(float, cols[:4])
                cat_id = int(cols[5])
            except ValueError:
                stats["dropped_invalid_box"] += 1
                continue

            canon = VISDRONE_MAP.get(cat_id)
            if canon is None:
                stats["dropped_unmapped_class"] += 1
                continue

            clean = _sanitize_xyxy(bx, by, bx + bw, by + bh, w, h, min_side=12.0)
            if clean is None:
                stats["dropped_invalid_box"] += 1
                continue
            boxes.append(
                BoxRecord(
                    class_name=canon,
                    class_id=CLASS_TO_ID[canon],
                    x1=clean[0],
                    y1=clean[1],
                    x2=clean[2],
                    y2=clean[3],
                )
            )
        if boxes:
            records.append(AnnotatedImage("visdrone_val", img_path, w, h, boxes))
    return records


def _select_balanced_records(
    road_records: list[AnnotatedImage],
    drone_records: list[AnnotatedImage],
    visdrone_records: list[AnnotatedImage],
    *,
    max_road: int,
    max_drone: int,
    max_visdrone: int,
    seed: int,
) -> list[AnnotatedImage]:
    rng = random.Random(seed)

    # Prioritize road scenes containing tactical_vehicle first so rare defense/emergency assets stay balanced
    road_tactical = [
        r for r in road_records
        if any(b.class_name == "tactical_vehicle" for b in r.boxes)
    ]
    road_truck = [
        r for r in road_records
        if r not in road_tactical and any(b.class_name == "truck_cargo" for b in r.boxes)
    ]
    road_other = [
        r for r in road_records
        if r not in road_tactical and r not in road_truck
    ]
    rng.shuffle(road_tactical)
    rng.shuffle(road_truck)
    rng.shuffle(road_other)
    picked_road = (road_tactical + road_truck + road_other)[:max_road]

    d_copy = list(drone_records)
    rng.shuffle(d_copy)
    picked_drone = d_copy[:max_drone]

    v_copy = list(visdrone_records)
    rng.shuffle(v_copy)
    picked_vis = v_copy[:max_visdrone]

    combined = picked_road + picked_drone + picked_vis
    rng.shuffle(combined)
    return combined


def _write_yolo_and_chips(
    records: list[AnnotatedImage],
    *,
    yolo_out: Path,
    chips_out: Path,
    val_ratio: float,
    max_chips_per_class: int,
    seed: int,
) -> dict[str, object]:
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (yolo_out / sub).mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        (chips_out / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    by_source: dict[str, list[AnnotatedImage]] = defaultdict(list)
    for rec in records:
        by_source[rec.source_dataset].append(rec)

    val_set: set[Path] = set()
    for items in by_source.values():
        items_copy = list(items)
        rng.shuffle(items_copy)
        n_val = max(1, int(round(len(items_copy) * val_ratio)))
        for it in items_copy[:n_val]:
            val_set.add(it.image_path)

    chip_counts: dict[str, dict[str, int]] = {"train": defaultdict(int), "val": defaultdict(int)}
    chip_limit = {"train": max_chips_per_class, "val": max(30, int(round(max_chips_per_class * 0.25)))}
    class_box_counts: dict[str, int] = defaultdict(int)
    yolo_counts = {"train": 0, "val": 0}
    chip_split_counts = {"train": 0, "val": 0}

    for idx, rec in enumerate(records):
        split = "val" if rec.image_path in val_set else "train"
        stem = f"{rec.source_dataset}_{idx:04d}_{_dedup_key(rec.image_path)}"
        dst_img = yolo_out / "images" / split / f"{stem}.jpg"
        dst_lbl = yolo_out / "labels" / split / f"{stem}.txt"

        img = cv2.imread(str(rec.image_path))
        if img is None:
            continue
        # Resize oversized >1280px scenes cleanly for fast YOLO dataloader I/O
        h, w = img.shape[:2]
        max_dim = max(w, h)
        scale = 1.0 if max_dim <= 960 else (960.0 / float(max_dim))
        if scale < 1.0:
            nw, nh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            save_img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            nw, nh = w, h
            save_img = img

        cv2.imwrite(str(dst_img), save_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        yolo_lines: list[str] = []

        for b_idx, box in enumerate(rec.boxes):
            sx1, sy1, sx2, sy2 = box.x1 * scale, box.y1 * scale, box.x2 * scale, box.y2 * scale
            bw = sx2 - sx1
            bh = sy2 - sy1
            if bw < 6.0 or bh < 6.0:
                continue
            cx = (sx1 + sx2) * 0.5 / float(nw)
            cy = (sy1 + sy2) * 0.5 / float(nh)
            wn = bw / float(nw)
            hn = bh / float(nh)
            yolo_lines.append(f"{box.class_id} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}")
            class_box_counts[box.class_name] += 1

            # Extract padded real crop for Stage-2 ResNet-18 classifier (balanced per split)
            if chip_counts[split][box.class_name] < chip_limit[split] and min(box.x2 - box.x1, box.y2 - box.y1) >= 20.0:
                pad_x = int(0.12 * (box.x2 - box.x1))
                pad_y = int(0.12 * (box.y2 - box.y1))
                x1i = max(0, int(box.x1) - pad_x)
                y1i = max(0, int(box.y1) - pad_y)
                x2i = min(w, int(box.x2) + pad_x)
                y2i = min(h, int(box.y2) + pad_y)
                crop = img[y1i:y2i, x1i:x2i]
                if crop.size > 0 and crop.shape[0] >= 20 and crop.shape[1] >= 20:
                    cls_dir = chips_out / split / box.class_name
                    cls_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(
                        str(cls_dir / f"{stem}_b{b_idx}.jpg"),
                        crop,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 92],
                    )
                    chip_counts[split][box.class_name] += 1
                    chip_split_counts[split] += 1

        dst_lbl.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        yolo_counts[split] += 1

    # Ensure every class has at least 1 val chip if present in train
    for cname in CANONICAL_CLASSES:
        tr_dir = chips_out / "train" / cname
        va_dir = chips_out / "val" / cname
        tr_files = sorted(tr_dir.glob("*.jpg")) if tr_dir.exists() else []
        va_files = sorted(va_dir.glob("*.jpg")) if va_dir.exists() else []
        if tr_files and not va_files:
            va_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tr_files[-1]), str(va_dir / tr_files[-1].name))

    names_map = {idx: name for idx, name in enumerate(CANONICAL_CLASSES)}
    data_yaml = {
        "path": str(yolo_out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(CANONICAL_CLASSES),
        "names": names_map,
    }
    (yolo_out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    (yolo_out / "classes.json").write_text(json.dumps(CANONICAL_CLASSES, indent=2), encoding="utf-8")

    return {
        "yolo_images": yolo_counts,
        "chips_per_class": {sp: dict(sorted(vals.items())) for sp, vals in chip_counts.items()},
        "chip_splits": chip_split_counts,
        "boxes_per_class": dict(sorted(class_box_counts.items())),
    }


def _populate_demo_feeds(
    road_records: list[AnnotatedImage],
    drone_records: list[AnnotatedImage],
    visdrone_records: list[AnnotatedImage],
    *,
    feeds_root: Path,
    frames_per_cam: int = 12,
) -> dict[str, int]:
    """Export crisp 640x360 real frames for each of the 4 ARGUS tactical camera feeds."""
    # Group VisDrone scenes by flight sequence ID so aerial feeds play continuously
    vis_by_seq: dict[str, list[AnnotatedImage]] = defaultdict(list)
    for rec in visdrone_records:
        seq = rec.image_path.stem.split("_")[0]
        vis_by_seq[seq].append(rec)
    rich_seqs = sorted(vis_by_seq.values(), key=len, reverse=True)

    tactical_road = [
        r for r in road_records
        if any(b.class_name == "tactical_vehicle" for b in r.boxes)
    ] or road_records

    # Ensure every UAV demo frame has clear bounding contrast & drone presence
    drone_frames = [
        r for r in drone_records
        if any((b.x2 - b.x1) * (b.y2 - b.y1) >= 400.0 for b in r.boxes)
    ] or drone_records

    assignments: dict[str, list[AnnotatedImage]] = {
        "CAM-DEL-01": tactical_road[:frames_per_cam],
        "CAM-LADH-02": (rich_seqs[0] if rich_seqs else visdrone_records)[:frames_per_cam],
        "CAM-MUM-03": (rich_seqs[1] if len(rich_seqs) > 1 else visdrone_records[frames_per_cam:])[:frames_per_cam],
        "CAM-BLR-04": drone_frames[:frames_per_cam],
    }

    written: dict[str, int] = {}
    for cam_id, recs in assignments.items():
        cam_dir = feeds_root / cam_id
        if cam_dir.exists():
            shutil.rmtree(cam_dir)
        cam_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for idx, rec in enumerate(recs):
            img = cv2.imread(str(rec.image_path))
            if img is None:
                continue
            resized = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
            # Subtle slight zoom shift per frame isn't applied to VisDrone real sequences
            out_file = cam_dir / f"frame_{idx:03d}.jpg"
            cv2.imwrite(str(out_file), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            count += 1
        written[cam_id] = count
    return written


def build_real_datasets(
    *,
    raw_dir: Path,
    yolo_out: Path,
    chips_out: Path,
    feeds_root: Path,
    max_road: int = 220,
    max_drone: int = 200,
    max_visdrone: int = 180,
    max_chips_per_class: int = 420,
    val_ratio: float = 0.16,
    keep_zips: bool = False,
    seed: int = 42,
) -> dict[str, object]:
    """Download public Kaggle + VisDrone datasets, clean boxes, and export unified splits."""
    for spec in DATASET_SPECS:
        download_and_extract(
            url=spec["url"],
            dest_dir=raw_dir / spec["key"],
            zip_path=raw_dir / spec["zip_name"],
            keep_zip=keep_zips,
        )

    stats: dict[str, int] = defaultdict(int)
    road_records = parse_kaggle_road_vehicles(raw_dir / "kaggle_road_vehicles", stats)
    drone_records = parse_kaggle_drone_uav(raw_dir / "kaggle_drone_uav", stats)
    visdrone_records = parse_visdrone_val(raw_dir / "visdrone_val", stats)

    print(
        f"[parsed] road_vehicles={len(road_records)} imgs, "
        f"drone_uav={len(drone_records)} imgs, visdrone_val={len(visdrone_records)} imgs"
    )

    if yolo_out.exists():
        shutil.rmtree(yolo_out)
    if chips_out.exists():
        shutil.rmtree(chips_out)

    selected = _select_balanced_records(
        road_records,
        drone_records,
        visdrone_records,
        max_road=max_road,
        max_drone=max_drone,
        max_visdrone=max_visdrone,
        seed=seed,
    )
    dataset_stats = _write_yolo_and_chips(
        selected,
        yolo_out=yolo_out,
        chips_out=chips_out,
        val_ratio=val_ratio,
        max_chips_per_class=max_chips_per_class,
        seed=seed,
    )
    feed_counts = _populate_demo_feeds(
        road_records,
        drone_records,
        visdrone_records,
        feeds_root=feeds_root,
        frames_per_cam=12,
    )

    report = {
        "sources": {
            "kaggle_road_vehicles": "ashfakyeafi/road-vehicle-images-dataset",
            "kaggle_drone_uav": "sshikamaru/drone-yolo-detection",
            "visdrone_val": "VisDrone2019-DET-val",
        },
        "canonical_classes": CANONICAL_CLASSES,
        "parsed_images": {
            "kaggle_road_vehicles": len(road_records),
            "kaggle_drone_uav": len(drone_records),
            "visdrone_val": len(visdrone_records),
        },
        "cleaning_audit": dict(sorted(stats.items())),
        "curated_splits": dataset_stats,
        "demo_feeds": feed_counts,
    }
    (yolo_out / "curation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--yolo-out", type=Path, default=Path("data/generated/isr_yolo"))
    ap.add_argument("--chips-out", type=Path, default=Path("data/generated/isr_chips"))
    ap.add_argument("--feeds-root", type=Path, default=Path("data/demo_feeds"))
    ap.add_argument("--max-road", type=int, default=220)
    ap.add_argument("--max-drone", type=int, default=200)
    ap.add_argument("--max-visdrone", type=int, default=180)
    ap.add_argument("--max-chips-per-class", type=int, default=420)
    ap.add_argument("--keep-zips", action="store_true")
    args = ap.parse_args()

    report = build_real_datasets(
        raw_dir=args.raw_dir,
        yolo_out=args.yolo_out,
        chips_out=args.chips_out,
        feeds_root=args.feeds_root,
        max_road=args.max_road,
        max_drone=args.max_drone,
        max_visdrone=args.max_visdrone,
        max_chips_per_class=args.max_chips_per_class,
        keep_zips=args.keep_zips,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
