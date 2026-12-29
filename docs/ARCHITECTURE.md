# ARGUS-Vision System Architecture

## 1. End-to-End Data Flow

```text
[4x Camera / RTSP / Synthetic ISR Streams]
       │
       ▼
[vision-engine (Python 3.12 · FastAPI :8200)]
  ├── Preprocessing: Laplacian Blur QC -> CLAHE Low-Light Enhancement -> Letterbox Resize
  ├── Stage 1 Detector: ONNX Runtime YOLOv8 (with OpenCV contrast fallback) + Vectorized NMS
  ├── Stage 2 Classifier: Batched ONNX Runtime ResNet-18 ROI attribute classification
  ├── Tracker: 6-State Kalman Filter [cx, cy, w, h, vx, vy] + IoU Greedy Association
  └── Geo Projection: OpenCV Planar Homography (px -> lat/lng) + Ray-Cast Geofence Check
       │
       ├──► MJPEG / Annotated Snapshot Endpoints (/api/v1/streams/{id}/snapshot.jpg)
       └──► Apache Kafka (`argus.detections`, `argus.alerts`) + HTTP Bridge Fallback
                 │
                 ▼
[control-plane-api (Node.js · NestJS 10 :4100)]
  ├── @EventPattern Kafka Consumer + ValidationPipe HTTP Ingestion
  ├── Alert Cooldown Deduplication + Operator-in-the-Loop Triage (ACK / ESCALATE / DISMISS)
  └── RxJS Server-Sent Events (/api/v1/events/stream) + OpenAPI (/api/docs)
                 │
                 ▼
[tactical-ui (React 19 · Vite · TypeScript · Tailwind :5173 / :80)]
  ├── Multi-Feed Edge Perception Wall (4x Live Annotated Streams)
  ├── Geospatial Theatre & Homography Sector Projection SVG Map
  ├── Operator-in-the-Loop Alert Triage Queue (SSE Real-Time)
  └── Inference Lab (Live Latency Profiler + Single-Image Diagnostic Upload)
```

## 2. Training, Data Cleaning & ONNX Optimization Pipeline

1. **Dataset Generation & Ingestion (`scripts/generate_isr_dataset.py`):** Produces COCO-formatted JSON annotations (`images`, `annotations`, `categories`) covering 6 tactical classes (`vehicle`, `truck_cargo`, `vessel`, `aircraft`, `uav_drone`, `person`).
2. **Data Cleaning & Split Preparation (`scripts/prepare_coco_yolo.py`):** Rejects non-finite, out-of-bounds, duplicate, and sub-8px degenerate bounding boxes; emits normalized YOLO `.txt` labels + `data.yaml`; crops padded ROI chips into `ImageFolder` splits.
3. **Model Training & ONNX Export (`scripts/train_yolo.py`, `scripts/train_classifier.py`):** Trains Ultralytics YOLOv8n and TorchVision ResNet-18 (`AdamW`, augmentation), exporting static/dynamic-batch FP32 ONNX models.
4. **Quantization & Benchmarking (`scripts/quantize_onnx.py`, `scripts/benchmark_inference.py`):** Applies ONNX Runtime dynamic `QUInt8` quantization and logs FP32 vs INT8 p50/p95 latency, FPS, and logit MAE parity.
