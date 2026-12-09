import os
import time
import cv2
import numpy as np
from ultralytics import YOLO

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODEL = REPO / "models" / "sealant_v3_seg.pt"

CAMERA_INDEX = 1          # 0 = laptop webcam | 1 = USB camera
SMOOTHING = 0.30          # Lower = steadier box (0.15-0.40)
HOLD_FRAMES = 3           # Frames to keep a box if it blinks out briefly
MAX_MATCH_DIST = 90       # Max pixel jump to treat as the same defect
LINE_THICKNESS = 2

# Tune each class separately (lower = easier to detect, higher = fewer false boxes)
CLASS_CONF = {
    "glass_crack": 0.25,
    "major_glass_scratches": 0.20,
    "minor_glass_scratches": 0.15,
    "missing_sealant": 0.15,
}

COLORS = {
    "glass_crack": (90, 59, 235),             # Red
    "major_glass_scratches": (247, 62, 140),  # Purple
    "minor_glass_scratches": (200, 250, 128), # Mint green
    "missing_sealant": (76, 245, 206),        # Lime yellow
}

def align_box_corners(prev_box, curr_box):
    best_box = curr_box
    best_dist = float("inf")
    for shift in range(4):
        rolled = np.roll(curr_box, shift, axis=0)
        dist = np.sum(np.linalg.norm(rolled - prev_box, axis=1))
        if dist < best_dist:
            best_dist = dist
            best_box = rolled
    return best_box

model = YOLO(MODEL)

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("No camera detected.")

active_boxes = []  # list of dicts: {"name", "box", "center", "conf", "missed"}
show_debug = False
min_conf = min(CLASS_CONF.values())

print("Running. Keys: 'd' = toggle debug scores | 's' = save snapshot | 'q' = quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(
        source=frame,
        conf=min_conf,
        retina_masks=True,
        verbose=False
    )

    r = results[0]
    output = frame.copy()
    matched_indices = set()
    new_boxes = []

    if r.boxes is not None and r.masks is not None and len(r.boxes) > 0:
        for cls_id, conf_val, poly in zip(r.boxes.cls, r.boxes.conf, r.masks.xy):
            if len(poly) < 3:
                continue
            name = model.names[int(cls_id)]
            score = float(conf_val)
            if score < CLASS_CONF.get(name, 0.25):
                continue

            rect = cv2.minAreaRect(poly.astype(np.float32))
            curr_box = cv2.boxPoints(rect).astype(np.float32)
            curr_center = curr_box.mean(axis=0)

            # Match to closest existing box of the same class
            best_idx = None
            best_dist = MAX_MATCH_DIST
            for idx, prev in enumerate(active_boxes):
                if idx in matched_indices or prev["name"] != name:
                    continue
                dist = np.linalg.norm(curr_center - prev["center"])
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx is not None:
                matched_indices.add(best_idx)
                prev_box = active_boxes[best_idx]["box"]
                aligned = align_box_corners(prev_box, curr_box)
                smoothed = SMOOTHING * aligned + (1.0 - SMOOTHING) * prev_box
                active_boxes[best_idx] = {
                    "name": name,
                    "box": smoothed,
                    "center": smoothed.mean(axis=0),
                    "conf": score,
                    "missed": 0,
                }
            else:
                new_boxes.append({
                    "name": name,
                    "box": curr_box,
                    "center": curr_center,
                    "conf": score,
                    "missed": 0,
                })

    kept = []
    for idx, item in enumerate(active_boxes):
        if idx not in matched_indices:
            item["missed"] += 1
        if item["missed"] <= HOLD_FRAMES:
            kept.append(item)
    active_boxes = kept + new_boxes

    for item in active_boxes:
        color = COLORS.get(item["name"], (255, 255, 255))
        pts = np.int32(np.round(item["box"]))
        cv2.drawContours(output, [pts], 0, color, LINE_THICKNESS, cv2.LINE_AA)

        if show_debug:
            x, y = int(pts[0][0]), max(20, int(pts[0][1]) - 6)
            cv2.putText(
                output,
                f"{item['name']} {item['conf']:.2f}",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

    cv2.imshow("Glass Defect Inspector", output)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("d"):
        show_debug = not show_debug
    elif key == ord("s"):
        os.makedirs("live_captures", exist_ok=True)
        filename = f"live_captures/capture_{int(time.time())}.jpg"
        cv2.imwrite(filename, output)
        print(f"Saved snapshot: {filename}")

cap.release()
cv2.destroyAllWindows()
