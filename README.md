# ARGUS-Vision — Multi-Feed ISR Computer Vision & Geospatial Command Pipeline

A full-stack, distributed Computer Vision perception engine and tactical operator console designed for multi-camera Intelligence, Surveillance, and Reconnaissance (ISR) streams. Combines **YOLOv8 + ResNet-18 ONNX Runtime inference**, **Kalman-IoU multi-object tracking**, **planar pixel-to-geo homography projection**, **Apache Kafka** streaming telemetry, a **NestJS** control-plane microservice, and a **React + TypeScript** tactical HUD—orchestrated with **Docker Compose** on Linux.

---

## Architecture

```text
4x Camera / RTSP / Synthetic ISR Feeds
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ vision-engine (Python 3.12 · FastAPI :8200)                             │
│  1. Preprocessing: Laplacian Blur QC -> CLAHE Low-Light -> Letterbox    │
│  2. Stage 1 Detector: ONNX Runtime YOLOv8 (with OpenCV fallback) + NMS  │
│  3. Stage 2 Classifier: Batched ONNX Runtime ResNet-18 ROI Classifier   │
│  4. Tracker: 6-State Kalman Filter [cx,cy,w,h,vx,vy] + IoU Assignment   │
│  5. Geo Projection: OpenCV Homography (px -> lat/lng) + Polygon Fence   │
└───────────────┬──────────────────────────────────────────┬──────────────┘
                │ MJPEG / Snapshots / Metrics              │ Kafka (`argus.detections`, `argus.alerts`)
                ▼                                          ▼ (with HTTP bridge fallback)
┌───────────────────────────┐            ┌────────────────────────────────┐
│ tactical-ui (:5173 / :80) │◄── SSE ────┤ control-plane-api (:4100)      │
│ React 19 · Vite · Tailwind│            │ Node.js · NestJS 10 · Swagger  │
│ · 4-Quad Live Camera Wall │            │ · Kafka Microservice Consumer  │
│ · Geospatial Theatre Map  │            │ · Cooldown Alert Deduplication │
│ · Operator Alert Triage   │            │ · Operator Triage Audit State  │
│ · Live Latency Profiler   │            │ · RxJS SSE Live Stream         │
└───────────────────────────┘            └────────────────────────────────┘
```

---

## Key Capabilities & JD Stack Coverage

- **Computer Vision Training & Data Cleaning (`vision-engine/scripts/`):**
  - `download_kaggle_datasets.py`: Acquires and audits real public datasets (**Kaggle `ashfakyeafi/road-vehicle-images-dataset`**, **Kaggle `sshikamaru/drone-yolo-detection`**, and **VisDrone2019-DET** — 6,403 parsed frames total), drops corrupt images, blank labels, ignored VisDrone regions, and sub-10px boxes, unifies annotations into 6 canonical classes (`person`, `tactical_vehicle`, `truck_cargo`, `two_wheeler`, `uav_drone`, `vehicle`), extracts ROI classification chips, and populates `data/demo_feeds/`.
  - `generate_isr_dataset.py` & `prepare_coco_yolo.py`: Deterministic offline COCO synthesis and COCO-to-YOLO sanitization pipeline for CI and reproducibility.
  - `train_yolo.py` & `train_classifier.py`: Fine-tunes COCO-pretrained **Ultralytics YOLOv8n** (`Precision 0.562`, `mAP50 0.270` across 2,618 validation instances) and ImageNet-pretrained **PyTorch/TorchVision ResNet-18** (`79.31%` val accuracy across 6 classes), exporting self-contained **ONNX** graphs (`argus_detector.onnx`, `argus_resnet18.onnx`).
- **Inference Optimization (`quantize_onnx.py`, `benchmark_inference.py`):**
  - Dynamic **INT8 (`QUInt8`) ONNX Runtime quantization** (`43,661 KB -> 10,969 KB`, **74.88% size reduction**) and p50/p95/p99 latency + FPS + logit MAE parity (`0.11117`) benchmarking.
- **OOP Tracking & Geospatial Math (`vision-engine/src/argus_vision/`):**
  - Constant-velocity 6-state Kalman Filter (`_BoxKalmanFilter`) + greedy IoU assignment (`KalmanIoUTracker`), planar `cv2.findHomography` geo-projection (`GeoProjector`), and ray-casting polygonal geofence alerts.
- **Microservices, Kafka & Operator Control Plane (`control-plane-api/`):**
  - Modular **NestJS 10** microservice consuming `argus.detections` and `argus.alerts` via `@nestjs/microservices` (Kafka) or HTTP ingestion, streaming live **SSE (`/api/v1/events/stream`)**, exposing Swagger OpenAPI (`/api/docs`), and persisting **Operator-in-the-Loop Triage** (`ACKNOWLEDGED`, `ESCALATED`, `DISMISSED`).
- **Tactical HUD (`tactical-ui/`):**
  - Dark obsidian **React 19 + TypeScript + Tailwind** command console with live 4-quad camera wall, India-theatre & sector homography projection SVG maps, SSE alert triage queue, and live frame-upload inference diagnostics.

---

## Quickstart

### 1. Run Locally (Zero External Infra Required)

```powershell
# Terminal 1 — NestJS Control Plane (:4100)
cd control-plane-api
npm install
npm run build
npm start

# Terminal 2 — Python Vision Engine (:8200)
cd vision-engine
..\.venv\Scripts\python.exe -m uvicorn argus_vision.api.main:app --port 8200

# Terminal 3 — React Tactical HUD (:5173)
cd tactical-ui
npm install
npm run dev
```

Open **`http://localhost:5173/`** for the live Tactical HUD and **`http://127.0.0.1:4100/api/docs`** for Swagger OpenAPI docs.

### 2. Download Kaggle + VisDrone Datasets & Train Pipeline

```powershell
cd vision-engine
..\.venv\Scripts\python.exe scripts/download_kaggle_datasets.py
..\.venv\Scripts\python.exe scripts/train_classifier.py --pretrained --epochs 4 --batch-size 32 --lr 0.0005
..\.venv\Scripts\python.exe scripts/train_yolo.py --model-cfg yolov8n.pt --epochs 5 --imgsz 320 --batch 16
..\.venv\Scripts\python.exe scripts/quantize_onnx.py --src models/artifacts/argus_resnet18.onnx --dst models/artifacts/argus_resnet18_int8.onnx
..\.venv\Scripts\python.exe scripts/benchmark_inference.py --fp32 models/artifacts/argus_resnet18.onnx --int8 models/artifacts/argus_resnet18_int8.onnx --out-json models/artifacts/benchmark_report.json
```

### 3. Run Full Production Stack (Docker Compose + Apache Kafka)

```bash
docker compose up --build
```

---

## Verification

- **Python Vision Engine (`vision-engine/`):** `ruff check`, `mypy src`, and `pytest -v` (preprocessing, COCO cleaning, Kalman-IoU tracking, homography geofencing, PyTorch ResNet-18 training + ONNX export + INT8 quantization, Ultralytics YOLOv8 ONNX export, FastAPI E2E).
- **NestJS Control Plane (`control-plane-api/`):** `npm run lint`, `npm run build`, `npm test` (Jest unit), `npm run test:e2e` (Supertest E2E).
- **React Tactical UI (`tactical-ui/`):** `npm run build` (`tsc -b && vite build`).
