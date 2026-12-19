"""Does a cleaned scan come closer to the other scan of the same spot?
conda run -n microhack python -I results/track_q/cleaning_test.py <repo root> <data folder> <repeat_pairs.json>

Analysis script as used on 2026-12-15 (track Q), kept for reruns."""
import sys, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy import ndimage as nd
from copilot.quality import nhf
from copilot.quality.repeat import *
from copilot.quality.repeat import _fft
J = json.load(open(sys.argv[3])); D = {d["name"]: d for d in (nhf.load_nhf(p) for p in nhf.list_files(Path(sys.argv[2])))}
size = np.sqrt(np.array(EDGES_NM[:-1]) * np.array(EDGES_NM[1:]))
def keep(im, curve):                      # weight each detail size by its predicted agreement
    k = np.hypot(np.fft.fftfreq(im.shape[0])[:, None], np.fft.fftfreq(im.shape[1])[None]) / 2.0
    w = np.interp(np.log(np.maximum(k, 1e-6)), np.log(1 / size), np.clip(curve, 0, 1)); return np.real(np.fft.ifft2(np.fft.fft2(im) * w))
rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
out = {}
for o in [o for o in J["pairs"] if o["res"] < 1]:
    for x, y in ((o["a"], o["b"]), (o["b"], o["a"])):
        a, b = D[x], D[y]; F, B = level(a["height_trace"]), level(a["height_retrace"]); C = combine(F, B); jd = combine(b["height_trace"], b["height_retrace"])
        cut, warp, _ = align(C, jd, 2.0); j = warp(jd); p = predict(F, B, 2.0)["curve"]
        M = {"forward only": F, "plain mean": 0.5 * (F + B), "combined": C, "combined+weighted": keep(C, p), "gauss 1 px of mean": nd.gaussian_filter(0.5 * (F + B), 1), "median 3x3 of mean": nd.median_filter(0.5 * (F + B), 3)}
        for k, v in M.items(): v = cut(v); out.setdefault(k, []).append(rms(v - v.mean() - j + j.mean()) * 1e3)
R = np.array([out[k] for k in out]); print("rms difference to the OTHER scan, pm, 33 pairs both ways:", R.shape)
for k, v in zip(out, R): print(f"  {k:20s} median {np.median(v):.1f}  closer than plain mean in {np.mean(v < R[1]):.0%}  than forward only in {np.mean(v < R[0]):.0%}")
