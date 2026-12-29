.PHONY: help download-data train-pipeline test-vision test-api build-ui docker-up docker-down

help:
	@echo "ARGUS-Vision Commands"
	@echo "  make download-data   - Download & clean Kaggle Road Vehicles, Kaggle Drone UAV, and VisDrone datasets"
	@echo "  make train-pipeline  - Train ResNet-18 & YOLOv8n on real curated datasets, quantize INT8, benchmark"
	@echo "  make test-vision     - Run ruff, mypy, and pytest in vision-engine"
	@echo "  make test-api        - Run lint, build, Jest unit, and e2e tests in control-plane-api"
	@echo "  make build-ui        - Build React tactical-ui"
	@echo "  make docker-up       - Launch Kafka, Vision Engine, NestJS Control Plane, and React HUD"

download-data:
	cd vision-engine && python scripts/download_kaggle_datasets.py

train-pipeline: download-data
	cd vision-engine && python scripts/train_classifier.py --pretrained --epochs 4 --batch-size 32 --lr 0.0005 && python scripts/train_yolo.py --model-cfg yolov8n.pt --epochs 5 --imgsz 320 --batch 16 && python scripts/quantize_onnx.py --src models/artifacts/argus_resnet18.onnx --dst models/artifacts/argus_resnet18_int8.onnx && python scripts/benchmark_inference.py --fp32 models/artifacts/argus_resnet18.onnx --int8 models/artifacts/argus_resnet18_int8.onnx --out-json models/artifacts/benchmark_report.json

test-vision:
	cd vision-engine && ruff check src scripts tests && mypy src && pytest -v

test-api:
	cd control-plane-api && npm run lint && npm run build && npm test && npm run test:e2e

build-ui:
	cd tactical-ui && npm run build

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
