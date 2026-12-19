"""The scans of the AlScN film, predicted without fitting anything on them: force from the distance curves of another day, loop gain read from the recorded lines (loop_gain.py, even drives only),
speed of the piezo from the grating. Writes scans.json.   python alscn_scans.py [processes]"""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np
from data import LEVER_SCANS, curves, scans
from fit_curves import best, detuning, sample
from twin import Loop, Twin, table

HERE = pathlib.Path(__file__).parent; P = best("alscn")["p"]; SCALE = P[3]
FREE = 0.857                                              # true / nominal free amplitude: the same in the distance curves and in the largest amplitude of the even-drive scans
PHASE0 = 91.384                                           # phase of the free lever on the day of the scans (header, "FreeAirPhase")
SPEED = 641.03 / 1.0016 / 512                             # the line takes 80 % of the half period, the rest is the turn ("Sample Rate" in the header): the tip moves 25 % faster than rate x length
D = scans(); RATE, NOM, SP = D["rate"], D["nominal"], D["setpoint"]
H, A, F = (D[k] for k in ("height", "amplitude", "phase"))
bad = (H.max(-1) - H.min(-1)) > 60                        # the tip never reached the surface or lost it: only at 0.25 lines/s and gain 10
for X in (H, A, F): X[bad] = np.nan
ERR = np.nanmedian(np.nanstd(A, axis=-1), axis=(3, 4, 5)); PHASE = np.nanmedian(np.nanmedian(F, axis=-1), axis=(3, 4, 5))
SURF = [(lambda q: q - np.polyval(np.polyfit(np.arange(256), q, 1), np.arange(256)))(H[1, d, 4, 1, 1, 0]) for d in (2, 6, 10)]                 # measured lines of even drives, 0.5 lines/s


def noise():
    """White noise of the detected amplitude (nm/sqrt(Hz)) from the free part of the calibration curves, after removing the thermal motion of the lever."""
    s = np.median([np.std(np.diff(c["approach"]["A"][np.argsort(c["approach"]["z"])[-200:]])) for c in curves()[::3]]) / np.sqrt(2) * SCALE
    return np.sqrt(s ** 2 / (2000 * np.pi / 2))             # 2 kHz filter stored in the header; thermal motion is slower than one sample and drops out of the difference


NOISE = noise(); GAIN = json.loads((HERE / "loop_gain.json").read_text())["alscn_gain"]; PIEZO = json.loads((HERE / "grating_params.json").read_text())["f_piezo"]


def one(a):
    r, d, s, gain, surf = a; t = Twin(LEVER_SCANS, sample(P), Loop(gain=gain / SCALE, noise=NOISE, f_piezo=PIEZO), dt=2e-6, seed=d * 8 + s)
    q = t.scan(SURF[surf], NOM[d] * FREE * SCALE, SP[s] / FREE, RATE[r] * SPEED, detune=detuning(PHASE0, LEVER_SCANS)); return float(q["amplitude"].std(1).mean() / SCALE), float(np.median(q["phase"])), float(np.median(q["peak_force"])), float(np.quantile(q["peak_force"], .95))


if __name__ == "__main__":
    table(sample(P)); cond = [(r, d, s) for r in range(5) for d in range(1, 11, 2) for s in range(8)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool: p = np.median(np.array(pool.map(one, [(*c, GAIN, k) for c in cond for k in (0, 1, 2)], chunksize=2)).reshape(len(cond), 3, 4), 1)
    (HERE / "scans.json").write_text(json.dumps(dict(gain=GAIN, noise=NOISE, cond=cond, twin=p.tolist(), err=[float(ERR[c]) for c in cond], phase=[float(PHASE[c]) for c in cond])))
    e = np.array([ERR[c] for c in cond]); f = np.array([PHASE[c] for c in cond]); r = np.array(cond)[:, 0]
    for i in range(5): u = r == i; print(f"{RATE[i]:g} lines/s: error twin/measured {np.exp(np.median(np.log(p[u, 0] / e[u]))):.2f}, factor {np.exp(np.median(np.abs(np.log(p[u, 0] / e[u])))):.2f}; phase error {np.median(np.abs(p[u, 1] - f[u])):.1f}", flush=True)
