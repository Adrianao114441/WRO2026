#!/usr/bin/env python3
"""
edge_logger.py - measure the temperature ALONG ONE INNER EDGE of a glass pane
(the line where the glass meets the frame) once per second and save it to CSV.

Why this edge: the glass-to-frame joint is where seal failures, air leaks and
thermal bridging show up. A healthy edge has an even temperature along its
length; a faulty spot is warmer or cooler than the rest of the edge.

How it works (every INTERVAL_S):
  1. read a temperature frame from the thermal camera
  2. pane_edges.detect_pane_edges() finds the outer + inner corner
  3. pick ONE inner edge (EDGE_CHOICE), starting at the inner corner
  4. sample a thin strip just on the GLASS side of that edge at N_POINTS
     positions -> temperature profile along the edge
  5. write one summary row + one profile row - ONLY if the edge was found in
     this frame (RECORD_ONLY_FOUND); frames without an edge leave a time gap

Outputs:
  edge_log.csv       one row per second: edge position, length, min/max/mean,
                     hot/cold spot contrast and where along the edge it is
  edge_profiles.csv  one row per second: elapsed_s, then N_POINTS temperatures
                     evenly spaced from the inner corner (p0) to the far end
                     of the edge (p<N-1>); the corner zone (SKIP_CORNER_PX) is NaN

Needs pane_edges.py (and thermal_camera.py for the real camera) in the same folder.
Edit SETTINGS, then:   python edge_logger.py      (q in the preview window = stop)
"""
import argparse
import csv
import warnings
import datetime as dt
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import pane_edges as pe

# =====================================================================
# SETTINGS - change these, then run:  python edge_logger.py
# =====================================================================
# Recording
DURATION_S      = 300        # how long to record [s]; 0 = until q / Ctrl+C
INTERVAL_S      = 1.0        # time between rows [s] (detection takes ~0.3 s)
LOG_FILE        = "edge_log.csv"
PROFILE_FILE    = "edge_profiles.csv"
PRINT_EVERY     = 10         # status line every N rows

# Screenshots when the edge is found
SAVE_SNAPSHOTS  = True
SNAPSHOT_DIR    = "edge_snapshots"
SNAPSHOT_LOST_S = 3          # edge must be missing at least this long [s] before finding
                             # it again counts as "found" (ignores 1-frame flicker)
SNAPSHOT_EVERY_S = 0         # 0 = only when the edge is found again after being lost;
                             # e.g. 10 = also every 10 s while it stays found
SNAPSHOT_ON_ALARM = 0        # also when a hot/cold spot exceeds this [C] (0 = off),
                             # at most once per SNAPSHOT_ALARM_GAP_S
SNAPSHOT_ALARM_GAP_S = 10
SNAPSHOT_MISSED_EVERY_S = 10 # also save a "missed" screenshot when NO edge is found, at
                             # most every N s (0 = off) - shows WHY detection failed
SNAPSHOT_RAW    = True       # also save the temperatures (.npy) for later analysis
SNAPSHOT_ZOOM   = 3          # image size = camera pixels x this
DECIMALS        = 2

# Which inner edge to measure
EDGE_CHOICE     = "longest"  # "longest", "vertical" or "horizontal" (as seen in the image)
TRACK_ANGLE_DEG = 15         # after the first frame, stay on the edge whose angle is
                             # within this of the previous one (so it doesn't swap arms)
RECORD_ONLY_FOUND = True     # True = write a row ONLY when the edge is detected in that frame
HOLD_LAST       = True       # (preview only) show the last edge position when detection misses
HOLD_MAX_S      = 10         # ... but only for this long

# The measuring strip (in camera pixels)
N_POINTS        = 100        # points along the edge
OFFSET_MIN_PX   = 2          # strip starts this far from the edge line, on the glass side
OFFSET_MAX_PX   = 6          # ... and ends here (values across the strip are averaged)
BLUR_OFFSET_K   = 1.0        # blurred picture: move the strip a further K x blur away from
                             # the edge, so it reads glass (or frame), not the smeared edge
SKIP_CORNER_PX  = 40         # ignore this much next to the corner: the frame corner is a
                             # thermal bridge and its heat leaks into the strip (your
                             # 24 Nov run: 27 of 31 alarms were inside 40 px of the corner)
SKIP_BORDER_PX  = 15         # ignore points this close to the image border: thermal
                             # cameras read differently at the edge of the picture

DETREND         = True       # hot/cold spot = difference from the trend along the edge

# Real-world size: measure the frame band (outer edge -> glass) with a ruler.
# The detector measures the same band in pixels, so mm/px follows automatically.
FRAME_BAND_MM   = 0          # e.g. 45; 0 = unknown -> lengths only in pixels

# Camera: "winusb" (real JS-MINI640 via thermal_camera.py) or "sim" (test data)
CAMERA          = "winusb"
WINUSB_MODEL    = 256        # sensor width of your module
SHOW_PREVIEW    = True       # live window with the measured edge drawn on it

# Simulation (CAMERA = "sim")
SIM_FAST        = True       # write the whole file instantly
SIM_ANGLE_DEG   = 15         # rotation of the simulated pane corner
SIM_BAND_PX     = 30         # frame band width
SIM_NOISE_C     = 0.10
SIM_JITTER_PX   = 1.5        # robot/arm wobble
SIM_DEFECT_AT_S = 60         # seal defect starts warming at this time
SIM_DEFECT_C    = 1.5        # final defect contrast [C]
SIM_DEFECT_AT_PX = 110       # defect position along the long inner edge [px from corner]
SIM_SEED        = 1
SIM_NO_EDGE_FRAC = 0.15      # fraction of frames with no corner in view (tests the skipping)
SIM_NO_EDGE_S   = (200, 215) # also a longer stretch with no edge (robot stepping) [s]
# =====================================================================

H, W = 192, 256
LOG_HEADER = ["timestamp", "elapsed_s", "detected", "inferred", "edge_angle_deg", "edge_length_px",
              "x_start", "y_start", "x_end", "y_end",
              "t_min", "t_max", "t_mean", "t_median", "t_std",
              "dt_hot", "hot_pos", "dt_cold", "cold_pos",
              "glass_mean", "frame_mean", "across_dt",
              "band_px", "mm_per_px", "edge_length_mm", "hot_pos_mm", "snapshot"]
# snapshot: file name of the screenshot saved with this row (empty if none)
# detected: 1 = found this frame (with RECORD_ONLY_FOUND every row is 1),
#           2 = held last position, 0 = no edge
# dt_hot / dt_cold: how far the hottest / coldest point sits above / below the
#   trend along the edge [C]; hot_pos / cold_pos: 0 = inner corner, 1 = far end
# across_dt: glass-side strip mean minus frame-side strip mean (seal quality)
# mm columns are NaN unless FRAME_BAND_MM is set


# ----------------------------------------------------------------- cameras
class WinUSBCamera:
    """Your thermal_camera.py; a background thread keeps reading (~25 fps)."""

    def __init__(self):
        try:
            import thermal_camera as tc
        except ImportError:
            raise RuntimeError("thermal_camera.py not found - keep it in this folder") from None
        ThermalCamera = tc.ThermalCamera
        self.tc = tc
        self.bad = 0
        self.cam = ThermalCamera(WINUSB_MODEL)
        self.cam.start()
        self.latest, self.error = None, None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        t0 = time.monotonic()
        while self.latest is None and time.monotonic() - t0 < 5:
            time.sleep(0.05)
        if self.latest is None:
            raise RuntimeError(f"No frame from the thermal camera in 5 s ({self.error})")

    def _parse(self, buf):
        """Tolerant parse: realign if the header is not at the start, reject
        frames with impossible temperatures. None = bad frame."""
        tc, w, h = self.tc, self.cam.width, self.cam.height
        temps = None
        try:
            temps = tc.parse_frame(buf, w, h)
        except ValueError:
            i = buf.find(tc.FRAME_MAGIC, 1)
            while temps is None and i != -1:
                try:
                    temps = tc.parse_frame(buf[i:], w, h)
                except ValueError:
                    i = buf.find(tc.FRAME_MAGIC, i + 1)
        if temps is None or not np.isfinite(temps).all() or temps.min() < -45 or temps.max() > 600:
            return None
        return temps.astype(np.float32)

    def _loop(self):
        while self.running:
            try:
                temps = self._parse(self.cam.read_frame())
                if temps is None:                   # bad frame: skip, keep the last good one
                    self.bad += 1
                    if self.bad % 10 == 0:
                        print(f"  {self.bad} bad camera frames in a row - restarting the stream")
                        self.cam.start()
                    continue
                self.bad = 0
                with self.lock:
                    self.latest = temps
            except Exception as e:
                self.error = e
                time.sleep(0.1)

    def read(self, t):
        if self.bad >= 60:
            raise RuntimeError("The camera keeps sending frames that can't be read - "
                               "unplug and replug it.")
        with self.lock:
            return self.latest.copy()

    def close(self):
        self.running = False
        self.thread.join(timeout=3)
        self.cam.close()


class SimCorner:
    """Fake pane corner in degC: glass, frame band, background, noise, wobble,
    and a seal defect along the long inner edge that warms up over time."""

    def __init__(self):
        self.rng = np.random.default_rng(SIM_SEED)
        self.yy, self.xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def read(self, t):
        a = np.deg2rad(SIM_ANGLE_DEG)
        c, s = np.cos(a), np.sin(a)
        cx = 70 + self.rng.normal(0, SIM_JITTER_PX)
        cy = 55 + self.rng.normal(0, SIM_JITTER_PX)
        u = (self.xx - cx) * c + (self.yy - cy) * s        # along the long inner edge
        v = -(self.xx - cx) * s + (self.yy - cy) * c       # across it (into the glass > 0)
        glass = (u > 0) & (v > 0)
        band = (u > -SIM_BAND_PX) & (v > -SIM_BAND_PX) & ~glass
        f = np.where(glass, 20.0, np.where(band, 22.5, 19.0)).astype(np.float32)
        if self.rng.random() < SIM_NO_EDGE_FRAC or SIM_NO_EDGE_S[0] <= t < SIM_NO_EDGE_S[1]:
            f = np.full_like(f, 20.0)                     # camera looking at plain glass
        f += 0.004 * self.xx + 0.3 * np.sin(2 * np.pi * t / 240)
        if t > SIM_DEFECT_AT_S:
            amp = min((t - SIM_DEFECT_AT_S) / 90, 1.0) * SIM_DEFECT_C
            f += glass * amp * np.exp(-((u - SIM_DEFECT_AT_PX) ** 2) / 120 - v ** 2 / 40)
        return f + self.rng.normal(0, SIM_NOISE_C, f.shape).astype(np.float32)

    def close(self):
        pass


# ----------------------------------------------------------------- edge
def _angle(d):
    return float(np.degrees(np.arctan2(d[1], d[0])) % 180)


def _adiff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def candidate_edges(result):
    """The two inner edges as dicts: start (at the inner corner), end, unit
    direction, unit normal pointing INTO THE GLASS, length, angle."""
    m = result.get("model")
    if not m:
        return []
    glass, _ = pe.region_masks(result)
    h, w = glass.shape
    ix, iy = m["inner"]
    out = []
    for ln in m["inner_lines"]:
        # segment that touches the inner corner
        sg = min(ln["segments"], key=lambda s: min(np.hypot(s["p1"][0] - ix, s["p1"][1] - iy),
                                                   np.hypot(s["p2"][0] - ix, s["p2"][1] - iy)))
        p1, p2 = np.array(sg["p1"], float), np.array(sg["p2"], float)
        if np.hypot(*(p2 - (ix, iy))) < np.hypot(*(p1 - (ix, iy))):
            p1, p2 = p2, p1
        d = p2 - p1
        L = float(np.linalg.norm(d))
        if L < 15:
            continue
        u = d / L
        n = np.array([-u[1], u[0]])
        # which side is glass? test a few points along the edge
        votes = 0
        for f in (0.3, 0.5, 0.7):
            x, y = p1 + u * L * f + n * (OFFSET_MAX_PX + 2)
            xi, yi = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
            votes += 1 if glass[yi, xi] else -1
        if votes < 0:
            n = -n
        out.append(dict(start=p1, end=p2, u=u, n=n, length=L, angle=_angle(d),
                        inferred=bool(ln.get("inferred")),
                        blur=float(m.get("blur_px", 0.0)), band=float(m.get("band_px", np.nan))))
    return out


def choose_edge(cands, prev):
    if not cands:
        return None
    if prev is not None:
        near = [c for c in cands if _adiff(c["angle"], prev["angle"]) < TRACK_ANGLE_DEG]
        if near:
            return min(near, key=lambda c: _adiff(c["angle"], prev["angle"]))
    if EDGE_CHOICE == "vertical":
        return min(cands, key=lambda c: _adiff(c["angle"], 90))
    if EDGE_CHOICE == "horizontal":
        return min(cands, key=lambda c: _adiff(c["angle"], 0))
    return max(cands, key=lambda c: c["length"])


def strip_profile(frame, edge, side=+1):
    """Mean temperature across the strip at N_POINTS positions along the edge.
    side=+1: glass side, side=-1: frame side."""
    h, w = frame.shape
    s = np.linspace(0, edge["length"], N_POINTS)          # p0 = corner, p(N-1) = far end
    blur = edge.get("blur", 0.0) or 0.0
    shift = max(0.0, BLUR_OFFSET_K * blur - OFFSET_MIN_PX)
    if side < 0 and np.isfinite(edge.get("band", np.nan)):     # stay inside the frame band
        shift = min(shift, max(0.0, edge["band"] / 2 - OFFSET_MAX_PX))
    offs = side * (shift + np.arange(OFFSET_MIN_PX, OFFSET_MAX_PX + 1, dtype=float))
    X = edge["start"][0] + s[:, None] * edge["u"][0] + offs[None, :] * edge["n"][0]
    Y = edge["start"][1] + s[:, None] * edge["u"][1] + offs[None, :] * edge["n"][1]
    ok = (X >= 0) & (X <= w - 1) & (Y >= 0) & (Y <= h - 1)
    vals = cv2.remap(frame.astype(np.float32), X.astype(np.float32), Y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    vals[~ok] = np.nan
    vals[s < SKIP_CORNER_PX] = np.nan                     # corner zone is not measured
    B = SKIP_BORDER_PX
    near_border = (X.mean(1) < B) | (X.mean(1) > w - 1 - B) | (Y.mean(1) < B) | (Y.mean(1) > h - 1 - B)
    vals[near_border] = np.nan                            # image border is not measured
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN rows -> NaN
        return np.nanmean(vals, axis=1)


def summarise(prof, frame_prof):
    good = np.isfinite(prof)
    if good.sum() < 3:
        return [np.nan] * 12
    p = prof[good]
    pos = np.linspace(0, 1, len(prof))[good]
    med = float(np.median(p))
    # Hot/cold spots are measured against the TREND along the edge (a straight
    # line fitted robustly), so a slow gradient - sun on one side - is not a defect.
    trend = np.full_like(p, med)
    if DETREND and len(p) >= 10:
        keep = np.ones(len(p), bool)
        for _ in range(2):                       # refit without the outliers
            coef = np.polyfit(pos[keep], p[keep], 1)
            res = p - np.polyval(coef, pos)
            lim = np.percentile(np.abs(res), 70)
            keep = np.abs(res) <= lim
        trend = np.polyval(coef, pos)
    r = p - trend
    ih, ic = int(np.argmax(r)), int(np.argmin(r))
    across = float(np.nanmean(prof) - np.nanmean(frame_prof)) if np.isfinite(frame_prof).any() else np.nan
    return [float(p.min()), float(p.max()), float(p.mean()), med, float(p.std()),
            float(r[ih]), float(pos[ih]), float(-r[ic]), float(pos[ic]),
            np.nan, np.nan, across]


def fmt(v, d=DECIMALS):
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return "NaN" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


# ----------------------------------------------------------------- preview
def draw_preview(frame, result, edge, row, detected, zoom=3):
    img = pe.draw(frame, result, zoom=zoom, show_text=False)
    if edge is not None:
        z = zoom
        for side, col in ((+1, (255, 0, 255)), (-1, (0, 200, 255))):
            a = edge["start"] + side * edge["n"] * OFFSET_MAX_PX
            b = edge["end"] + side * edge["n"] * OFFSET_MAX_PX
            cv2.line(img, tuple(int(v * z) for v in a), tuple(int(v * z) for v in b), col, 1, cv2.LINE_AA)
        cv2.line(img, tuple(int(v * z) for v in edge["start"]), tuple(int(v * z) for v in edge["end"]),
                 (255, 0, 255), 3, cv2.LINE_AA)
        if np.isfinite(row[16]):
            hp = edge["start"] + edge["u"] * edge["length"] * row[16] + edge["n"] * 4
            cv2.circle(img, tuple(int(v * z) for v in hp), 8, (0, 0, 255), 2, cv2.LINE_AA)
    status = {1: "edge found", 2: "edge HELD (detection missed)", 0: "NO EDGE"}[detected]
    txt = f"{status} | len {row[5] if detected else 0:.0f}px"
    if np.isfinite(row[15]):
        txt += f" | hot +{row[15]:.2f} @ {row[16]:.2f} | cold -{row[17]:.2f} @ {row[18]:.2f}"
    cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    return img


def save_snapshot(frame, result, edge, row, detected, elapsed, why):
    """Annotated thermal image (+ raw temperatures) for this moment.
    File name: edge_<date>_<time>_t<seconds>_<reason>.png"""
    img = draw_preview(frame, result, edge, row, detected, zoom=SNAPSHOT_ZOOM)
    stamp = row[0].replace("-", "").replace(":", "").replace("T", "_").split(".")[0]
    label = f"t = {elapsed:.0f} s  ({why})   {row[0].replace('T', ' ')[:19]}"
    cv2.putText(img, label, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    name = f"edge_{stamp}_t{elapsed:05.0f}_{why}"
    cv2.imwrite(str(Path(SNAPSHOT_DIR) / f"{name}.png"), img)
    if SNAPSHOT_RAW:
        np.save(Path(SNAPSHOT_DIR) / f"{name}.npy", frame.astype(np.float32))
    return f"{name}.png"


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default=CAMERA, choices=["winusb", "sim"])
    ap.add_argument("--duration", type=float, default=DURATION_S)
    ap.add_argument("--interval", type=float, default=INTERVAL_S)
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    try:
        cam = WinUSBCamera() if args.camera == "winusb" else SimCorner()
    except RuntimeError as e:
        raise SystemExit(f"\n{e}\n")
    fast = args.camera == "sim" and SIM_FAST
    preview = SHOW_PREVIEW and not args.no_preview and not fast

    f_log = open(LOG_FILE, "w", newline="")
    w_log = csv.writer(f_log)
    w_log.writerow(LOG_HEADER)
    f_pro = open(PROFILE_FILE, "w", newline="")
    w_pro = csv.writer(f_pro)
    w_pro.writerow(["elapsed_s"] + [f"p{i}" for i in range(N_POINTS)])

    start_wall, start = dt.datetime.now(), time.monotonic()
    prev, prev_t, last_band = None, -1e9, np.nan
    last_found_t, last_snap_t, last_alarm_snap_t, shots = -1e9, -1e9, -1e9, 0
    last_missed_snap_t, missed_shots = -1e9, 0
    if SAVE_SNAPSHOTS:
        Path(SNAPSHOT_DIR).mkdir(exist_ok=True)
    n = found = held = saved = 0
    print(f"Camera: {args.camera} | edge: {EDGE_CHOICE} | logging every {args.interval:g} s to "
          f"{LOG_FILE} + {PROFILE_FILE}" + ("" if fast else "  (q = stop)"))
    try:
        while True:
            elapsed = n * args.interval if fast else time.monotonic() - start
            if args.duration and elapsed >= args.duration:
                break
            frame = cam.read(elapsed)
            result = pe.detect_pane_edges(frame)
            edge = choose_edge(candidate_edges(result), prev)
            detected = 1
            if edge is None:
                if HOLD_LAST and prev is not None and elapsed - prev_t <= HOLD_MAX_S:
                    edge, detected = prev, 2
                else:
                    detected = 0
            else:
                prev, prev_t = edge, elapsed
            found += detected == 1
            held += detected == 2

            if edge is not None:
                prof = strip_profile(frame, edge, +1)
                frame_prof = strip_profile(frame, edge, -1)
                stats = summarise(prof, frame_prof)
                m = result.get("model") or {}
                stats[9] = m.get("glass_mean", np.nan)
                stats[10] = m.get("frame_mean", np.nan)
                geo = [edge["inferred"] * 1, edge["angle"], edge["length"],
                       *edge["start"], *edge["end"]]
                if m.get("band_px"):
                    band_px = m["band_px"]
                elif detected == 2:
                    band_px = last_band          # held edge: keep the last band width
                else:
                    band_px = np.nan
                last_band = band_px
                mmpp = FRAME_BAND_MM / band_px if FRAME_BAND_MM and np.isfinite(band_px) else np.nan
                scale = [band_px, mmpp, edge["length"] * mmpp, stats[6] * edge["length"] * mmpp]
            else:
                prof = np.full(N_POINTS, np.nan)
                stats = [np.nan] * 12
                geo = [0] + [np.nan] * 6
                scale = [np.nan] * 4
            stamp = (start_wall + dt.timedelta(seconds=elapsed)).isoformat(timespec="milliseconds")
            row = [stamp, round(elapsed, 3), detected] + geo + stats + scale
            record = detected == 1 or not RECORD_ONLY_FOUND

            # ---- screenshot when the edge is found
            shot_name, why = "", ""
            if SAVE_SNAPSHOTS and detected == 1:
                spot = max(np.nan_to_num(row[15]), np.nan_to_num(row[17]))
                if elapsed - last_found_t > SNAPSHOT_LOST_S:
                    why = "found"
                elif SNAPSHOT_EVERY_S and elapsed - last_snap_t >= SNAPSHOT_EVERY_S:
                    why = "interval"
                elif SNAPSHOT_ON_ALARM and spot > SNAPSHOT_ON_ALARM and \
                        elapsed - last_alarm_snap_t >= SNAPSHOT_ALARM_GAP_S:
                    why = "alarm"
                    last_alarm_snap_t = elapsed
                if why:
                    shot_name = save_snapshot(frame, result, edge, row, detected, elapsed, why)
                    last_snap_t = elapsed
                    shots += 1
                    print(f"  [screenshot] t={elapsed:6.1f}s  {why:8s} -> {shot_name}")
            elif SAVE_SNAPSHOTS and SNAPSHOT_MISSED_EVERY_S and detected != 1 and \
                    elapsed - last_missed_snap_t >= SNAPSHOT_MISSED_EVERY_S:
                save_snapshot(frame, result, edge if detected == 2 else None, row, detected,
                              elapsed, "missed")
                last_missed_snap_t = elapsed
                missed_shots += 1
            if detected == 1:
                last_found_t = elapsed

            if record:
                w_log.writerow([row[0], f"{row[1]:.3f}", detected, int(geo[0])] +
                               [fmt(v) for v in row[4:]] + [shot_name])
                w_pro.writerow([f"{elapsed:.3f}"] + [fmt(v) for v in prof])
                f_log.flush()
                f_pro.flush()
                saved += 1

            if n % PRINT_EVERY == 0:
                if edge is not None:
                    mm = f" = {row[24]:.0f}mm" if np.isfinite(row[24]) else ""
                    print(f"  t={elapsed:6.1f}s  edge {edge['angle']:5.1f} deg {edge['length']:4.0f}px{mm}  "
                          f"mean {row[12]:6.2f}  hot +{row[15]:.2f} @ {row[16]:.2f}  "
                          f"{'(held - not recorded)' if not record else ''}")
                else:
                    print(f"  t={elapsed:6.1f}s  no edge found - not recorded")
            if preview:
                cv2.imshow("edge logger", draw_preview(frame, result, edge, row, detected))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            n += 1
            if not fast:
                time.sleep(max(0.0, start + n * args.interval - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        f_log.close()
        f_pro.close()
        if preview:
            cv2.destroyAllWindows()
        if n:
            print(f"Checked {n} frames, edge found in {found} ({100 * found / n:.0f}%). "
                  f"Saved {saved} rows to {LOG_FILE}"
                  + (f" and {shots} screenshots (+{missed_shots} 'missed') to {SNAPSHOT_DIR}/."
                     if SAVE_SNAPSHOTS else "."))


if __name__ == "__main__":
    sys.exit(main())
