# Visible-Light Defect Detection (YOLO)

The thermal logger in the root README measures *temperature* along one glass
edge. This system works on the **visible-light USB camera** and finds four
defect types anywhere in frame, by appearance rather than by heat.

```text
 USB camera  --->  live_cam.py  --->  YOLO11n-seg  --->  rotated boxes per class
 (640x480)         per frame          models/sealant_v3_seg.pt
```

## Classes

| Class | Colour in the overlay |
|---|---|
| `glass_crack` | red |
| `major_glass_scratches` | purple |
| `minor_glass_scratches` | mint green |
| `missing_sealant` | lime yellow |

## The models

Both are YOLO11n trained on the Glass Sealant Inspection dataset (v3, 4 classes).

| File | Task | mAP50 | mAP50-95 | Precision | Recall | Epochs |
|---|---|---|---|---|---|---|
| `models/sealant_v3_seg.pt` | **segmentation** (recommended) | **0.984** | **0.683** | 0.966 | 0.969 | 89 |
| `models/sealant_v3_detect.pt` | detection only | 0.959 | 0.461 | 0.946 | 0.947 | 83 |

Figures are box metrics on the validation split. The segmentation model wins on
every one of them, and its masks are what let the scripts draw **rotated** boxes
that follow a crack's true angle instead of axis-aligned rectangles -- so it is
the default in both scripts. Its mask metrics are lower than its box metrics
(mAP50 0.803, mAP50-95 0.401), which is expected: outlining a hairline crack
pixel-perfectly is harder than locating it.

These two were picked from five trained runs; `sealant_v1-2`, `v1-3` and `v2`
scored lower on every metric and are not included.

## Run it

```powershell
uv add ultralytics opencv-python

# live camera
uv run python vision/live_cam.py

# the committed test split, annotated into vision/predictions/
uv run python vision/predict_images.py
```

`live_cam.py` keys: `d` toggles confidence scores, `s` saves a snapshot to
`live_captures/`, `q` quits.

### Settings worth touching

| Setting | File | Default | Meaning |
|---|---|---|---|
| `CAMERA_INDEX` | `live_cam.py` | 1 | 0 = laptop webcam, 1 = USB camera. Run `scan_cameras.py` if unsure |
| `CLASS_CONF` | `live_cam.py` | 0.15-0.25 | Per-class confidence. Lower catches more and adds false boxes |
| `SMOOTHING` | `live_cam.py` | 0.30 | Lower = steadier box, slower to follow real movement |
| `HOLD_FRAMES` | `live_cam.py` | 3 | Frames a box survives after the model stops seeing it, so it doesn't flicker |
| `MAX_MATCH_DIST` | `live_cam.py` | 90 | Max pixel jump still treated as the same defect between frames |
| `DRAW_MODE` | `predict_images.py` | `rotated_box` | `rotated_box`, `smooth_outline` or `box` |

## Retraining

The dataset is **not** in this repo -- it is about 180 MB. Export it from
Roboflow (workspace, project and version are recorded in `vision/data.yaml`),
unzip it next to `vision/`, then:

```powershell
uv run python vision/train_seg.py
```

`vision/convert_to_seg.py` converts box labels to the polygon format the
segmentation model needs, for a dataset exported as plain detection.

## Scope

Trained and validated on glass panels in one lab under one lighting setup.
Treat the numbers above as in-domain performance, not a general guarantee:
different glass, framing or lighting will need more labelled captures and a
further fine-tune.
