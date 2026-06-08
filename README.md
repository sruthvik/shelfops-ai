# ShelfOps AI — Real-Time Retail Shelf Monitoring

A production-grade computer vision and agentic AI system that detects shelf products, identifies SKUs, flags inventory issues, and generates associate tasks automatically.

---

## Problem Statement

Retail stores lose significant revenue from out-of-stock and misplaced products. Manual shelf audits are slow and inconsistent. ShelfOps AI automates shelf monitoring using computer vision and LLM-powered task generation.

**Three problems solved:**
- Out-of-stock detection
- Low stock detection
- Misplaced product / planogram violation detection

---

## Architecture

```
Shelf Image
    ↓
YOLO (product detection) → bounding boxes
    ↓
Zone Mapper → assigns each product to shelf zone (A1-C3)
    ↓
DINOv2 + FAISS (SKU recognition) → product identity
    ↓
Rule Engine → compares vs planogram → flags issues
    ↓
Claude Agent → generates structured associate tasks
    ↓
Human-in-the-loop → auto-approve (conf > 0.85) or review (0.60-0.85)
```

---

## Dataset

| Dataset | Purpose | Size |
|---------|---------|------|
| SKU-110K | YOLO product detection training | 3,000 train / 500 val images |
| Custom crops | DINOv2 catalog references | 10 SKUs, 2 refs each |

SKU-110K contains dense retail shelf images with 147 products per image on average.

---

## Models

**Detection: YOLOv8s fine-tuned on SKU-110K**
- Chosen over nano for better recall on dense shelves
- Transfer learning from COCO weights
- Single class detection (product) — SKU identity handled separately

**SKU Recognition: DINOv2 + FAISS**
- Embedding-based approach instead of classifier
- New SKUs added by updating FAISS index — no retraining required
- 384-dimensional embeddings, cosine similarity search

**Agent: Claude (claude-sonnet-4-6)**
- Converts structured detection results into human-readable tasks
- Runs asynchronously — not in the critical CV path

---

## Evaluation

| Metric | Value |
|--------|-------|
| Precision | 0.909 |
| Recall | 0.842 |
| mAP50 | 0.881 |
| mAP50-95 | 0.547 |
| Training time | 1.99 hours (T4 GPU) |
| Epochs | 50 |

Recall prioritized over precision — missing a shelf issue is more expensive than a false alert.

---

## Latency Benchmark

| Experiment | Model | Resolution | p50 | p95 | p99 | Detections |
|-----------|-------|-----------|-----|-----|-----|-----------|
| Baseline (API) | YOLOv8s | 640 | 27ms | 40ms | — | 160 |
| Inference only | YOLOv8s | 640 | 11ms | 12ms | 13ms | 159 |
| Higher resolution | YOLOv8s | 960 | 32ms | 33ms | — | 160 |
| Highest resolution | YOLOv8s | 1280 | 37ms | 39ms | — | 160 |
| Nano pretrained | YOLOv8n | 640 | 8ms | 9ms | 9ms | 7 |
| ONNX export | YOLOv8s | 640 | 14ms | 15ms | 17ms | 159 |

Target p95: 100ms — all trained configurations meet target.

Key finding: ONNX showed no speedup on T4 GPU — PyTorch CUDA kernels already optimal.
Key finding: Resolution does not significantly impact inference speed on T4.

---

## Confidence Thresholds

| Confidence | Action |
|-----------|--------|
| Above 0.85 | Auto-create task |
| 0.60 - 0.85 | Send to human review |
| Below 0.60 | Ignore |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|---------|-------------|
| GET | / | Service info |
| GET | /health | Health check |
| POST | /analyze/image | Full pipeline inference |
| GET | /tasks | List generated tasks |
| GET | /issues | List detected issues |
| POST | /tasks/{id}/approve | Approve a task |
| POST | /tasks/{id}/reject | Reject a task |

---

## Tradeoffs

**Accuracy vs Latency:** Larger model improves detection but increases inference time. YOLOv8s chosen as best balance.

**Recall vs Precision:** Higher recall catches more shelf issues. We prioritize recall — missing an issue is more expensive than a false alert.

**Rules vs LLM:** Rule engine handles fast deterministic detection. LLM handles flexible task generation and runs asynchronously.

**Detection vs Recognition:** Separated intentionally. Embedding-based recognition allows adding new SKUs without retraining the detector.

**ONNX vs PyTorch:** ONNX provides no benefit on GPU but would help CPU/edge deployment significantly.

---

## Known Limitations

- SKU catalog contains only 8 SKUs — unknown rate 38% on test images
- 3x3 zone grid too coarse for high-resolution images
- No object tracking implemented yet — each frame processed independently

---

## Future Improvements

- Fine-tune YOLOv8n on SKU-110K for faster inference
- Expand catalog to full retailer product database
- Add ByteTrack object tracking for video pipeline
- TensorRT FP16 optimization for edge deployment
- Finer zone grid aligned to actual shelf rows

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Object Detection | YOLOv8s (Ultralytics) |
| SKU Recognition | DINOv2 + FAISS |
| Agent | Claude (Anthropic) |
| Backend | FastAPI + Uvicorn |
| Training | PyTorch 2.8, CUDA 13 |
| Hardware | Tesla T4 (15GB VRAM) |

---

## Resume Bullets

ShelfOps AI — Real-Time Retail Shelf Monitoring Agent
Built a real-time retail CV and agentic AI system using YOLO, DINOv2, FAISS, FastAPI, and Claude to detect shelf products, recognize SKUs, identify low-stock and planogram issues, and generate associate task recommendations.

Fine-tuned YOLOv8s on SKU-110K achieving mAP50 of 0.881 and 12ms p95 inference. Implemented embedding-based SKU recognition with FAISS enabling zero-retraining catalog updates. Designed human-in-the-loop agent workflow with confidence thresholds converting visual detections into structured restocking tasks.