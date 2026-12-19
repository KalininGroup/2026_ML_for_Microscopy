import json
import numpy as np

# --- settings ---
SIM = "outputs/sim/"
OUT = "outputs/programmes.json"
RUNS = ["V_rate2", "P1_nominal", "V_rate10", "V_hold10", "V_hold90", "P2_heldout"]
SMOOTH_S = 300           # window for drift-rate estimates
FRAME_S = 512            # one 256-line image
THRESH = [1.0, 0.2]      # lateral drift-rate thresholds, nm/min

report = {}
# --- per programme: settling after the last plateau, drift within a frame ---
for name in RUNS:
    d = np.load(SIM + name + ".npz")
    t = d["t"]
    sp = d["setpoint"]
    lat = d["drift"][:, :2]
    k = np.ones(SMOOTH_S) / SMOOTH_S
    vx = np.gradient(np.convolve(lat[:, 0], k, mode="same")) * 60
    vy = np.gradient(np.convolve(lat[:, 1], k, mode="same")) * 60
    speed = np.hypot(vx, vy)
    top = sp.max()
    plateau = int(np.argmax(sp >= top - 1e-9))
    end = plateau + int(np.argmax(sp[plateau:] < top - 1e-9))
    rec = dict(plateau_min=float(t[plateau] / 60), hold_min=float((end - plateau) / 60))
    for th in THRESH:
        ok = np.nonzero(speed[plateau:end] < th)[0]
        rec["settle_%.1f_nm_per_min" % th] = None if len(ok) == 0 else float(ok[0] / 60)
    for after in [0, 10, 30]:
        i0 = plateau + after * 60
        if i0 + FRAME_S < end:
            rec["frame_drift_nm_after_%d_min" % after] = float(np.hypot(*(lat[i0 + FRAME_S] - lat[i0])))
    rec["max_lateral_nm"] = float(np.hypot(lat[:, 0], lat[:, 1]).max())
    rec["max_z_nm"] = float(np.abs(d["drift"][:, 2]).max())
    rec["residual_after_cooling_nm"] = [float(v) for v in d["drift"][-1]]
    report[name] = rec
    print(name, {a: (round(b, 1) if isinstance(b, float) else b) for a, b in rec.items()})

# --- repeated cycles: does each cycle repeat the previous one? ---
d = np.load(SIM + "P1x3_repeat.npz")
sp = d["setpoint"]
rises = np.nonzero(np.diff((sp > 25.0 + 1e-9).astype(int)) == 1)[0]
L = rises[1] - rises[0]
cyc = [d["drift"][r:r + L] for r in rises]
slip = d["parts"][:, 0]
rep = dict(cycle_start_min=[float(r / 60) for r in rises])
for a, b in [(0, 1), (1, 2)]:
    diff = cyc[b] - cyc[a]
    rep["rms_cycle%d_minus_cycle%d_nm" % (b + 1, a + 1)] = [float(np.sqrt(np.mean(diff[:, i]**2))) for i in range(3)]
rep["slip_offset_at_cycle_starts_nm"] = [float(slip[r]) for r in rises] + [float(slip[-1])]
rep["drift_at_cycle_starts_nm"] = [d["drift"][r].tolist() for r in rises] + [d["drift"][-1].tolist()]
report["repeat_cycle"] = rep
print("repeat", rep)
json.dump(report, open(OUT, "w"), indent=1)
print("saved", OUT)
