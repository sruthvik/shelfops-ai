# ShelfOps AI — Test Results

Pipeline tested across 5 different shelf scenarios.
All images from SKU-110K validation set — never seen during training.

---

## Test Results

| Scenario | Detections | Detection ms | Wall ms | Status |
|---------|-----------|-------------|---------|--------|
| Dense shelf — good lighting | 160 | 11ms | 37ms | PASS |
| Sparse shelf — bright lighting | 131 | 15ms | 37ms | PASS |
| Poor lighting — dark image | 164 | 12ms | 30ms | PASS |
| Very dense — uniform products | 137 | 17ms | 43ms | PASS |
| Different store layout | 188 | 15ms | 42ms | PASS |

All scenarios under 100ms p95 target.

---

## Observations

**Poor lighting (164 detections):**
Model handles dark images well — SKU-110K training data includes varied lighting.
Detection count actually higher than good lighting — model confident on darker products.

**Different store layout (188 detections):**
Highest detection count across all scenarios.
Model generalizes well to unseen store formats.

**Sparse shelf (131 detections):**
Lowest count — correct behavior, fewer products present.
Model not hallucinating detections on empty space.

**Cold start latency:**
First request after server start takes 980ms — model warming up on GPU.
All subsequent requests: 12-43ms.
Production fix: warm up model at server startup with a dummy inference call.

---

## Known Failure Cases

**SKU recognition on unseen products:**
38% of detections return UNKNOWN — catalog only has 8 SKUs.
This is expected for MVP — full retailer catalog would reduce unknowns significantly.

**Zone grid on high resolution images:**
3x3 grid too coarse for images above 2000px.
Each zone covers multiple shelf rows — misplacement detection less accurate.

**Planogram accuracy:**
Mock planogram based on guesses — not real retailer data.
All zones flagged as misplaced because planogram doesn't match actual shelf layout.

---

## Conclusion

The CV pipeline (detection + zone mapping) works reliably across all 5 scenarios.
Latency target of 100ms p95 met in all cases after warmup.
Main limitations are in SKU recognition catalog size and planogram accuracy,
both of which require real retailer data to resolve.