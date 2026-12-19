import json
import os
import numpy as np

# --- settings ---
SIM = "outputs/sim/P1_nominal.npz"
OUT = "outputs/scans"
N = 256                  # pixels per line and lines per image
FIELD_NM = 2000.0        # scan size
LINE_S = 2.0             # trace + retrace time per line
PITCH_NM = 250.0         # pillar pitch of the reference surface
PILLAR_NM = 20.0         # pillar height
STARTS_MIN = [10.0, 20.0, 45.0, 62.0, 100.0]
LABELS = ["heating ramp", "start of hold", "late hold", "cooling", "after cooling"]
os.makedirs(OUT, exist_ok=True)
sim = np.load(SIM)
t_sim = sim["t"]
drift = sim["drift"]
scale_t = sim["parts"][:, 3]

# --- reference height map: smooth pillar lattice plus three particles (breaks periodicity) ---
xs = (np.arange(N) + 0.5) * FIELD_NM / N
X, Y = np.meshgrid(xs, xs)
particles = [(430.0, 1520.0, 18.0), (1310.0, 610.0, 25.0), (1690.0, 1730.0, 15.0)]
heights = {}
for name, (px, py) in {"ref": (X, Y)}.items():
    u = np.cos(2 * np.pi * px / PITCH_NM)
    v = np.cos(2 * np.pi * py / PITCH_NM)
    h = PILLAR_NM / (1 + np.exp(-6 * (u + v - 0.6)))
    for cx, cy, r in particles:
        h = h + 30.0 * np.exp(-((px - cx)**2 + (py - cy)**2) / (2 * r * r))
    heights[name] = h
ref = heights["ref"]

# --- simulate each scan: pixel times along the trace, surface probed at drifted position ---
report = []
images = []
for s0, lab in zip(STARTS_MIN, LABELS):
    tl = s0 * 60 + np.arange(N)[:, None] * LINE_S + (np.arange(N)[None, :] + 0.5) * (LINE_S / 2) / N
    dx = np.interp(tl, t_sim, drift[:, 0])
    dy = np.interp(tl, t_sim, drift[:, 1])
    dz = np.interp(tl, t_sim, drift[:, 2])
    sc = np.interp(tl, t_sim, scale_t)
    px = X * sc - dx
    py = Y * sc - dy
    u = np.cos(2 * np.pi * px / PITCH_NM)
    v = np.cos(2 * np.pi * py / PITCH_NM)
    h = PILLAR_NM / (1 + np.exp(-6 * (u + v - 0.6)))
    for cx, cy, r in particles:
        h = h + 30.0 * np.exp(-((px - cx)**2 + (py - cy)**2) / (2 * r * r))
    raw = h + dz
    flat = raw - np.median(raw, axis=1, keepdims=True)    # usual line levelling
    # apparent position of each particle: centroid of the brightest pixels near the expected spot
    found = []
    for cx, cy, r in particles:
        ey = (cy + dy.mean()) / sc.mean()
        ex = (cx + dx.mean()) / sc.mean()
        if not (60 < ex < FIELD_NM - 60 and 60 < ey < FIELD_NM - 60):
            found.append([np.nan, np.nan])      # drifted out of the field of view
            continue
        guess_r = int(np.argmin(np.abs(xs - ey)))
        guess_c = int(np.argmin(np.abs(xs - ex)))
        r0 = max(guess_r - 40, 0)
        c0 = max(guess_c - 40, 0)
        win = flat[r0:guess_r + 40, c0:guess_c + 40]
        top = win >= np.percentile(win, 99.5)
        rr, cc = np.nonzero(top)
        found.append([xs[c0 + int(round(cc.mean()))] - cx, xs[r0 + int(round(rr.mean()))] - cy])
    found = np.array(found)
    rec = dict(label=lab, start_min=s0, frame_s=N * LINE_S,
               drift_start_nm=[float(dx[0, 0]), float(dy[0, 0]), float(dz[0, 0])],
               drift_change_in_frame_nm=[float(dx[-1, -1] - dx[0, 0]), float(dy[-1, -1] - dy[0, 0]),
                                         float(dz[-1, -1] - dz[0, 0])],
               scale_error_pct=float(100 * (sc.mean() - 1)),
               line_offset_range_nm=float(np.ptp(np.median(raw, axis=1))),
               particle_shift_nm=[[None if np.isnan(v) else float(v) for v in f] for f in found],
               twin_drift_mid_frame_nm=[float(dx.mean()), float(dy.mean()), float(dz.mean())])
    report.append(rec)
    images.append(flat)
    print("%-15s start %5.1f min | drift in frame x %6.1f y %6.1f z %7.1f nm | scale %+.2f %% | particle shifts %s | twin mean drift %s" % (
        lab, s0, rec["drift_change_in_frame_nm"][0], rec["drift_change_in_frame_nm"][1],
        rec["drift_change_in_frame_nm"][2], rec["scale_error_pct"], np.round(found).tolist(), np.round(rec["twin_drift_mid_frame_nm"][:2]).tolist()))
np.savez_compressed(OUT + "/scans.npz", ref=ref, images=np.array(images), starts=np.array(STARTS_MIN),
                    labels=np.array(LABELS), field_nm=FIELD_NM)
json.dump(report, open(OUT + "/scans.json", "w"), indent=1)
print("saved", OUT)
