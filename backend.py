
import os, json, time, uuid
import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

app = FastAPI(title="ShelfOps AI", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model ONCE at startup
print("Loading YOLO model...")
yolo = YOLO("/teamspace/studios/this_studio/runs/shelfops_v1/weights/best.pt")
print("YOLO ready")

# In-memory stores
issues_store = []
tasks_store  = []

def build_grid(w, h):
    cell_w, cell_h = w / 3, h / 3
    row_labels = ["A", "B", "C"]
    grid = {}
    for r in range(3):
        for c in range(3):
            zone_name = f"{row_labels[r]}{c+1}"
            grid[zone_name] = {
                "x1": int(c * cell_w), "y1": int(r * cell_h),
                "x2": int((c+1) * cell_w), "y2": int((r+1) * cell_h),
            }
    return grid

def assign_zone(cx, cy, grid):
    for zone_name, bounds in grid.items():
        if bounds["x1"] <= cx < bounds["x2"] and bounds["y1"] <= cy < bounds["y2"]:
            return zone_name
    return None

@app.get("/")
def root():
    return {"service": "ShelfOps AI", "status": "running", "version": "0.1.0"}

@app.get("/health")
def health():
    return {"status": "healthy", "timestamp": time.time()}

@app.get("/tasks")
def list_tasks():
    return {"count": len(tasks_store), "tasks": tasks_store}

@app.get("/issues")
def list_issues():
    return {"count": len(issues_store), "issues": issues_store}

@app.post("/tasks/{task_id}/approve")
def approve_task(task_id: str):
    for t in tasks_store:
        if t["id"] == task_id:
            t["review_status"] = "approved"
            t["approved"] = True
            return {"status": "approved", "task": t}
    raise HTTPException(status_code=404, detail="Task not found")

@app.post("/tasks/{task_id}/reject")
def reject_task(task_id: str):
    for t in tasks_store:
        if t["id"] == task_id:
            t["review_status"] = "rejected"
            t["approved"] = False
            return {"status": "rejected", "task": t}
    raise HTTPException(status_code=404, detail="Task not found")

@app.post("/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    contents = await file.read()
    arr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    h, w = frame.shape[:2]
    t_start = time.time()

    # Detection
    t0 = time.time()
    results = yolo.predict(source=frame, conf=0.25, iou=0.45, verbose=False)
    detection_ms = round((time.time() - t0) * 1000, 2)
    boxes = results[0].boxes

    # Zone grid
    grid = build_grid(w, h)

    # Process detections
    detections = []
    zone_counts = {z: 0 for z in grid}
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = box.conf[0].item()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        zone = assign_zone(cx, cy, grid)
        if zone:
            zone_counts[zone] += 1
        detections.append({
            "x1": round(x1), "y1": round(y1),
            "x2": round(x2), "y2": round(y2),
            "conf": round(conf, 3),
            "zone": zone,
        })

    total_ms = round((time.time() - t_start) * 1000, 2)

    zone_summary = [{"zone": z, "count": c} for z, c in zone_counts.items()]

    return {
        "status": "success",
        "image_size": {"width": w, "height": h},
        "total_detections": len(detections),
        "detection_ms": detection_ms,
        "total_ms": total_ms,
        "zones": zone_summary,
        "detections": detections[:10],
    }

from fastapi.responses import HTMLResponse

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    with open("/teamspace/studios/this_studio/dashboard.html") as f:
        return f.read()
