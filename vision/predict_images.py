import os
import cv2
import numpy as np
from ultralytics import YOLO

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODEL = REPO / "models" / "sealant_v3_seg.pt"

model = YOLO(MODEL)

source_dir = REPO / "test" / "images"   # the test split committed in this repo
output_dir = REPO / "vision" / "predictions"
os.makedirs(output_dir, exist_ok=True)

# "rotated_box"    = crisp straight rectangles tilted to match crack angles (cleanest)
# "smooth_outline" = straightened polygon outline (good if cracks curve sharply)
# "box"            = standard flat horizontal/vertical rectangles
DRAW_MODE = "rotated_box"
LINE_THICKNESS = 2

COLORS = {
    "glass_crack": (90, 59, 235),             # Red
    "major_glass_scratches": (247, 62, 140),  # Purple
    "minor_glass_scratches": (200, 250, 128), # Mint green
    "missing_sealant": (76, 245, 206),        # Lime yellow
}

results = model.predict(
    source=str(source_dir),
    conf=0.25,
    retina_masks=True,
    verbose=False
)

for r in results:
    img = r.orig_img.copy()

    if r.boxes is not None and len(r.boxes) > 0:
        if DRAW_MODE in ("rotated_box", "smooth_outline") and r.masks is not None:
            for cls_id, poly in zip(r.boxes.cls, r.masks.xy):
                if len(poly) < 3:
                    continue
                name = model.names[int(cls_id)]
                color = COLORS.get(name, (255, 255, 255))

                if DRAW_MODE == "rotated_box":
                    rect = cv2.minAreaRect(poly.astype(np.float32))
                    box = np.int32(cv2.boxPoints(rect))
                    cv2.drawContours(img, [box], 0, color, LINE_THICKNESS, cv2.LINE_AA)
                else:
                    pts = poly.astype(np.int32).reshape((-1, 1, 2))
                    epsilon = 0.015 * cv2.arcLength(pts, True)
                    smooth_pts = cv2.approxPolyDP(pts, epsilon, True)
                    cv2.polylines(img, [smooth_pts], True, color, LINE_THICKNESS, cv2.LINE_AA)
        else:
            for box in r.boxes:
                name = model.names[int(box.cls[0])]
                color = COLORS.get(name, (255, 255, 255))
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), color, LINE_THICKNESS, cv2.LINE_AA)

    filename = os.path.basename(r.path)
    cv2.imwrite(os.path.join(output_dir, filename), img)

print(f"Done! Clean images saved to {output_dir}")
