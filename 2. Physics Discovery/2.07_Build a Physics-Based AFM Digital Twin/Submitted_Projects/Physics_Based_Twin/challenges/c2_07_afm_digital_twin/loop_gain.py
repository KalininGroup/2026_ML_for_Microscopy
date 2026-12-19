"""The gain of the feedback loop read directly from the recorded lines, without any model of the force. Writes loop_gain.json.   python loop_gain.py
An integral controller moves the piezo at a speed proportional to the amplitude error: dz/dt = gain x (setpoint - amplitude). Height and amplitude are both recorded, so the
gain is the slope of one against the other. If the gain typed into the instrument was applied, the slope must follow it."""
import json, pathlib
import numpy as np
from data import CAL_DRIVES, DWELL, ROOT, grating_scans

HERE = pathlib.Path(__file__).parent


def slope(heights, amplitudes, dwell, reach=3):
    """heights, amplitudes: lines in scan order (nm). The step from one pixel to the next is explained by the amplitude of the pixels around it (filters delay both by a
    fraction of a pixel); the sum of the weights is the gain in nm/s per nm. Returns gain and share of the variance of the steps explained."""
    X, y = [], []
    for h, a in zip(heights, amplitudes):
        k = np.arange(reach + 1, len(h) - reach - 2); m = np.stack([a[k + j] for j in range(-reach, reach + 2)], 1); d = np.diff(h)[k]; X.append(m - m.mean(0)); y.append(d - d.mean())
    X, y = np.concatenate(X), np.concatenate(y); c = np.linalg.lstsq(X, y, rcond=None)[0]; return -c.sum() / dwell, 1 - (y - X @ c).var() / y.var()


if __name__ == "__main__":
    g = grating_scans(); r = np.array([slope([h[0], h[1][::-1]], [a[0], a[1][::-1]], DWELL) for h, a in zip(g["height"], g["amplitude"])]); cal = ~g["test"] & (r[:, 1] > .8); q = r[:, 0] / g["gain"]
    unit = float(np.median(q[cal])); print(f"grating, calibration settings: {unit:.1f} nm/s per nm for each unit of gain, 5-95 % {np.quantile(q[cal], .05):.0f}-{np.quantile(q[cal], .95):.0f}, {cal.sum()} of {(~g['test']).sum()} settings with a clear slope; explained {np.median(r[cal, 1]):.2f}")
    t = g["test"] & (r[:, 1] > .8); print(f"  held-out settings: {np.median(q[t]):.1f} ({t.sum()} of {g['test'].sum()})")
    z = np.load(ROOT / "data/260507-300kHz-AlScN.npz"); D = z["data"][:, :, :, :3, 1] * 1e9; out = {}
    for i, rate in enumerate(z["scan_rate"]):
        for j, gain in enumerate(z["i_gain"][:3]):
            v = [slope([c[0], c[1][::-1]], [c[2], c[3][::-1]], DWELL * 1.0016 / rate) for d in CAL_DRIVES for c in D[i, d, :, j] if np.ptp(c[0]) < 60]; v = np.array(v); out[f"{rate:g} lines/s, gain {gain}"] = [float(np.median(v[:, 0])), float(np.median(v[:, 1]))]
            print(f"AlScN {rate:g} lines/s, typed gain {gain}: {np.median(v[:, 0]):.0f} nm/s per nm, explained {np.median(v[:, 1]):.2f}")
    best = [v[0] for k, v in out.items() if k.startswith("4 ")]; (HERE / "loop_gain.json").write_text(json.dumps(dict(grating_per_unit=unit, grating_gain=g["gain"].tolist(), grating_slope=r.tolist(), alscn=out, alscn_gain=float(np.median(best)))))
