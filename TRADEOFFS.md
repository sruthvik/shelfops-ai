# ShelfOps AI — Tradeoff Analysis

Every design decision in this system involved a tradeoff.
This document records what was measured and why each decision was made.

---

## 1. Model Size — YOLOv8s vs YOLOv8n

| | YOLOv8s | YOLOv8n |
|---|---|---|
| p95 inference | 12.3ms | 8.5ms |
| Detections (fine-tuned) | 159 | not tested |
| Detections (COCO pretrained) | — | 7 |
| Parameters | 11.1M | 3.2M |

**Decision: YOLOv8s**
Nano is 1.4x faster but detected only 7 products when pretrained on COCO.
Without fine-tuning on SKU-110K, nano is unusable for dense shelf detection.
YOLOv8s fine-tuned detects 159 products at 12.3ms p95 — well under 100ms target.
Nano fine-tuned on SKU-110K is a future optimization target.

---

## 2. Image Resolution — 640 vs 960 vs 1280

| Resolution | p50 | p95 | Detections |
|-----------|-----|-----|-----------|
| 640x640 | 27ms | 40ms | 160 |
| 960x960 | 32ms | 33ms | 160 |
| 1280x1280 | 37ms | 39ms | 160 |

**Decision: 640px**
All resolutions produced identical detection counts on our test image.
640px has lowest API overhead and smallest network payload.
Higher resolution may help detect smaller products in real deployments — worth testing.

---

## 3. Model Format — PyTorch vs ONNX

| Format | p50 | p95 | p99 |
|--------|-----|-----|-----|
| PyTorch | 12.2ms | 12.9ms | 13.0ms |
| ONNX | 13.8ms | 15.0ms | 17.1ms |

**Decision: PyTorch for GPU, ONNX for edge**
ONNX was 0.86x slower on T4 GPU — PyTorch CUDA kernels already optimal.
ONNX would provide 2-3x speedup on CPU-only edge devices.
For cloud GPU deployment, PyTorch is the right choice.

---

## 4. Detection vs Recognition — One model vs Two

Option A: One large classifier — detects product AND identifies SKU together.
Option B: Two models — YOLO detects location, DINOv2 identifies SKU.

**Decision: Two models (Option B)**
Retail catalogs change constantly — new products added weekly.
With one classifier, every new SKU requires full retraining.
With FAISS, new SKUs are added by computing one embedding — no retraining.
Separation also makes debugging easier — each model has one clear responsibility.

---

## 5. Rules vs LLM for Issue Detection

Option A: LLM decides whether shelf has issues.
Option B: Rule engine detects issues, LLM only generates task wording.

**Decision: Rules for detection, LLM for wording (Option B)**
Rules are deterministic, fast (under 5ms), and debuggable.
LLM adds latency (300-500ms) and cost per call.
Putting LLM in the critical detection path would break our 100ms target.
LLM runs asynchronously after detection — best of both worlds.

---

## 6. Recall vs Precision

| Metric | Value |
|--------|-------|
| Precision | 0.909 |
| Recall | 0.842 |

**Decision: Prioritize Recall**
Missing a shelf issue (false negative) means wrong inventory decision.
A false positive (wrong detection) goes to human review — low cost.
In retail, the cost of missing an out-of-stock is higher than the cost of a review.

---

## 7. Confidence Thresholds

| Threshold | Action | Reasoning |
|-----------|--------|-----------|
| Above 0.85 | Auto-approve task | High confidence — no human needed |
| 0.60-0.85 | Human review | Uncertain — human faster than wrong action |
| Below 0.60 | Ignore | Too uncertain — save for retraining data |

**Decision: Three-tier threshold**
Blind trust in model creates bad operational tasks.
Sending everything to review defeats automation purpose.
Three tiers balance automation with safety.

---

## Summary Table

| Decision | Chosen | Alternative | Key Reason |
|----------|--------|-------------|-----------|
| Model size | YOLOv8s | YOLOv8n | Nano needs fine-tuning first |
| Resolution | 640px | 960/1280px | No accuracy gain, lower overhead |
| Format | PyTorch | ONNX | ONNX slower on GPU |
| Architecture | Two models | One model | Catalog flexibility |
| Issue detection | Rules | LLM | Speed + determinism |
| Metric priority | Recall | Precision | Miss cost > false alert cost |