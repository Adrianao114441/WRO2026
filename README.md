# WRO 2026 — Quadruped Vacuum-Adhesion Climbing Robot

**Team PCMSCO01, Macau — WRO Puerto Rico**

A wall-climbing robot that inspects glass curtain walls. It carries two cameras
and runs two independent inspection systems, because the defects they find are
not the same kind of thing:

| System | Sensor | Finds | Where |
|---|---|---|---|
| **Thermal edge logging** | JS-MINI640 thermal, 256×192 | Seal defects, by temperature along the glass edge | this README |
| **Visible-light detection** | USB camera, 640×480 | Cracks, scratches, missing sealant, by appearance | [`vision/`](vision/README.md) |

Thermal finds what you cannot see — a cold leak or a failing seal behind the
frame shows as a dip or ridge in temperature. The visible-light model finds what
you can see but would have to look closely for, and finds it in every frame.

## Repository layout

```text
edge_logger.py              thermal: find the glass edge, sample 100 points/second
plot_edge_3d.m              thermal: MATLAB 3D surface of temperature vs distance vs time
edge_profiles.csv           thermal: the recorded temperature curves
edge_log.csv                thermal: per-second summary and the length scale
scan_cameras.py             lists cameras and checks the thermal module's driver

models/
  sealant_v3_seg.pt         YOLO11n-seg, 4 defect classes, box mAP50 0.984
  sealant_v3_detect.pt      YOLO11n detection, box mAP50 0.959
vision/
  README.md                 model metrics, settings, retraining
  live_cam.py               live USB-camera inference
  predict_images.py         annotates the committed test/ split
  train_seg.py              retraining entry point
  convert_to_seg.py         box labels -> polygon labels
  data.yaml                 class names and the Roboflow source
  training_results/         curves, confusion matrices, per-epoch metrics
test/                       held-out image + label split used for evaluation
```

## Quick start

```powershell
uv sync                     # thermal pipeline deps
uv add ultralytics          # vision deps

uv run python scan_cameras.py        # which camera is which
uv run python vision/live_cam.py     # live defect detection
uv run python edge_logger.py         # thermal edge recording
```

The glass dataset (~180 MB) is **not** in this repository — export it from
Roboflow using the details in `vision/data.yaml`. The trained weights are
committed, so inference works without it.

---

# Part 1 — Thermal Glass-Edge Inspection: Edge Logger → MATLAB 3D Model

The wall-climbing robot's arm holds a thermal camera over a window corner.
`edge_logger.py` finds the inner edge of the glass pane in each frame and records
its temperature at 100 points along the edge, once per second.
`plot_edge_3d.m` turns that recording into a **3D surface** of temperature over
distance along the edge and time. On that surface, seal defects show up as ridges (warm) or dips (cold).

```text
 Thermal camera  ──►  edge_logger.py  ──►  edge_profiles.csv  ──►  plot_edge_3d.m  ──►  edge_3d.png
 (JS-MINI640,         finds the edge,      edge_log.csv            3D surface
  256×192, °C)        samples 100 points
```

---

## 1. Record: `edge_logger.py`

### Setup (once)

```powershell
uv sync          # numpy, opencv, scipy, pyusb, libusb-package
```

To read real temperatures, the thermal module must use the **WinUSB** driver.
Bind it once with [Zadig](https://zadig.akeo.ie): Options → List All Devices → **UVC Camera (2BDF 0102)** → WinUSB → Replace Driver.
Then check it:

```powershell
uv run python scan_cameras.py      # should end with READY
```

### Run

```powershell
uv run python edge_logger.py               # real camera
uv run python edge_logger.py --camera sim  # simulated corner with a seal defect (no camera needed)
uv run python edge_logger.py --duration 600 --no-preview
```

Each second it:

1. Finds the pane corner in the thermal image (`pane_edges.py` + `corner_fit.py`, which also works on blurred images).
2. Picks **one inner edge**, where the glass meets the frame.
3. Samples a thin strip **2–6 px inside the glass** at **100 points** along that edge.
4. Writes one row to each CSV, **only if the edge was found** in that frame.

### Settings (top of the file)

| Setting | Default | Meaning |
|---|---|---|
| `DURATION_S` | 300 | Recording length [s]; 0 = until `q` / Ctrl+C |
| `INTERVAL_S` | 1.0 | Time between rows [s] |
| `EDGE_CHOICE` | `"longest"` | Which inner edge: `longest`, `vertical` or `horizontal` |
| `RECORD_ONLY_FOUND` | True | Skip seconds without an edge, which leaves gaps in time |
| `N_POINTS` | 100 | Points along the edge (columns `p0`…`p99`) |
| `OFFSET_MIN_PX` / `OFFSET_MAX_PX` | 2 / 6 | Measuring strip distance from the edge, on the glass side |
| `SKIP_CORNER_PX` | 40 | Ignore the corner itself (it's a thermal bridge, not a defect) |
| `SKIP_BORDER_PX` | 15 | Ignore points near the image border |
| `FRAME_BAND_MM` | 0 | Real frame width in mm (measure it with a ruler); when set, the 3D graph's distance axis is in **mm** instead of px |
| `SAVE_SNAPSHOTS` | True | Screenshots to `edge_snapshots/` (`.png` + `.npy` °C) |

> Each run **overwrites** `edge_profiles.csv` and `edge_log.csv`. Rename them first to keep an old recording.

---

## 2. The data

### `edge_profiles.csv`: the input to the 3D model

One row per second, holding the full temperature curve along the edge:

```text
elapsed_s, p0, p1, ..., p99
```

- `p0` is at the inner corner and `p99` at the far end of the edge.
- Points in the skipped corner or border zone are empty (NaN).
- Seconds where the edge wasn't found have no row.

### `edge_log.csv`: used for the length scale

One summary row per second. The 3D model only reads `edge_length_px` (and the
mm scale when `FRAME_BAND_MM` is set) to convert point numbers into real
distance. The file also holds the edge position and angle, min/max/mean °C,
detrended hot and cold spots, and glass vs frame temperature.

---

## 3. Model: `plot_edge_3d.m`

Runs in **MATLAB Online** (the free tier is enough) or MATLAB desktop:

1. Upload `plot_edge_3d.m`, `edge_profiles.csv` and `edge_log.csv` to the **same folder**.
2. Press **Run** (F5).
3. The 3D figure opens (drag it to rotate) and is saved as `edge_3d.png` (200 dpi).

### What the graph shows

| Axis | Quantity |
|---|---|
| **x** | Distance along the edge from the inner corner (px, or mm when the scale is known) |
| **y** | Time (s) |
| **z and colour** | Temperature (°C) |

Each second is one curve along the whole edge. Together, all 100 points over all
seconds form a continuous surface.

- **Ridge growing over time at one position:** a local warming defect, such as a failing seal or a hot spot.
- **Dip that persists:** a cold leak or air gap.
- **Whole surface rising or falling:** the whole pane is warming or cooling (sun, weather). Not a defect.
- **Black line** (`showMean`): the edge mean over time.

### How it is built

1. **Load:** read `edge_profiles.csv` and keep the rows inside `tStart`–`tEnd`.
2. **Scale:** convert the point index to distance. The scale is mm if `edge_log.csv` has `mm_per_px`, px from `edge_length_px` otherwise, and % of the edge if there is no log file.
3. **Clean:** keep only the measured section of the edge, i.e. positions with data in at least `minData` of the seconds.
4. **Smooth:** a moving average along the edge (`smoothPts`) and over time (`smoothS`), ignoring NaNs.
5. **Time grid:** place each row on a regular grid at the normal time step.
   Missing seconds stay **NaN**, so they appear as holes, not as invented data:
   ```matlab
   row   = round((t - t(1)) / dtStep) + 1;
   tGrid = t(1) + (0:max(row) - 1).' * dtStep;
   Z = nan(numel(tGrid), size(prof, 2));
   Z(row, :) = prof;
   ```
6. **Plot:** `surf` (and/or `plot3` curves), with a colour bar and a light theme.
7. **Summary:** the Command Window prints the time range, the edge section used, the temperature range and the **hottest spot** (°C, distance from the corner, time).

### Settings (top of the file)

| Setting | Default | Meaning |
|---|---|---|
| `profFile`, `logFile` | `edge_profiles.csv`, `edge_log.csv` | Input files |
| `style` | `'surface'` | `'surface'`, `'lines'` (one curve every `lineStepS` s) or `'both'` |
| `lineStepS` | 10 | Seconds between curves for `lines` / `both` |
| `showMean` | true | Draw the edge-mean line |
| `minData` | 0.5 | Keep edge positions measured in at least this share of seconds |
| `smoothPts` | 3 | Smoothing along the edge [points] (0 = none) |
| `smoothS` | 3 | Smoothing over time [s] (0 = none) |
| `tStart`, `tEnd` | 0, `inf` | Plot only part of the recording |
| `cmap` | `'turbo'` | Colour map: `turbo`, `hot`, `parula`, `jet` |
| `viewAngle` | `[-40 30]` | Starting view [azimuth elevation] |
| `savePNG`, `pngFile`, `pngDPI` | true, `edge_3d.png`, 200 | Output image |

---

## 4. Example

```powershell
uv run python edge_logger.py --camera sim     # 5 min test recording, instant
```

Upload the two CSVs with `plot_edge_3d.m` to MATLAB Online and press **Run**.
The simulation adds a seal defect that starts warming at **60 s**, about **110 px from the corner**.
It appears on the surface as a ridge that grows from that point onwards.
The simulation also leaves out a stretch around 200–215 s, which shows up as a gap.

To keep a real recording:

```powershell
ren edge_profiles.csv edge_profiles_pane1.csv
ren edge_log.csv      edge_log_pane1.csv
```

Then set `profFile` and `logFile` in `plot_edge_3d.m` to the new names.

---

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `No rows in edge_profiles.csv for that time range` | Check `tStart` / `tEnd`, and that the edge was found at least once (the CSV isn't empty) |
| `Data dimensions must agree` in `surf` | Use the latest `plot_edge_3d.m` (time-grid fix above) |
| Gaps in the surface | Normal: seconds where the edge wasn't found aren't recorded |
| Surface missing near the corner | Normal: `SKIP_CORNER_PX` ignores the corner zone; lower `minData` to show sparsely measured positions |
| Distance axis only in px | Set `FRAME_BAND_MM` in `edge_logger.py` before recording |
| Graph dark or unreadable | The script forces a light theme; switch MATLAB to light mode if it's an older version |
| Logger finds no camera | Run `scan_cameras.py`; redo the Zadig step if WinUSB was removed |
| `corner-model fit is OFF` | `uv add scipy` |

---

# Part 2 — Visible-Light Defect Detection

A YOLO11n segmentation model finds four defect classes — `glass_crack`,
`major_glass_scratches`, `minor_glass_scratches` and `missing_sealant` — in the
USB camera feed, drawing rotated boxes that follow each crack's true angle.

| Model | Task | mAP50 | mAP50-95 | Epochs |
|---|---|---|---|---|
| `models/sealant_v3_seg.pt` | segmentation (default) | **0.984** | **0.683** | 89 |
| `models/sealant_v3_detect.pt` | detection | 0.959 | 0.461 | 83 |

```powershell
uv run python vision/live_cam.py         # live camera
uv run python vision/predict_images.py   # annotate the test/ split
```

**Full documentation — classes, tuning, retraining, and the limits of these
numbers — is in [`vision/README.md`](vision/README.md).**
