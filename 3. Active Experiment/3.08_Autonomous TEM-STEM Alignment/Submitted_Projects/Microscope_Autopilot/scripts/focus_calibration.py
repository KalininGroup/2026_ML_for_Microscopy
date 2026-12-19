"""Measure the CTF fit's bias on local TRAINING seeds (1001+), for the focus calibration in submissions/tem_align.py.

Uses tem.challenge + tem.reveal offline, as the challenge README allows. Never run it on development or
leaderboard seeds, and never call these from a submission.

    python scripts/focus_calibration.py curve 1001,1002,1003 results/calibration/fit_vs_true_defocus.json
    python scripts/focus_calibration.py astig 1004,1005 results/calibration/fit_astigmatism.json

Set TEMVIEW_ROOT to the TEM-view checkout if it is not at vendor/TEM-view.
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TEMVIEW_ROOT", str(ROOT / "vendor" / "TEM-view"))
sys.path.insert(0, os.environ.get("TEMVIEW_KIT", str(ROOT / "vendor" / "TEM-view-hackathon-2026" / "kit")))
import temview_kit as tk  # noqa: E402


def _null(tem, mis, dx=0.0, dy=0.0):
    x, y = -mis["A1"][0] + dx, -mis["A1"][1] + dy
    tem.aberrations(A1=(math.hypot(x, y), (math.degrees(math.atan2(y, x)) / 2.0) % 180.0))


def curve(seeds, out):
    """fit_ctf's defocus reading against the TRUE defocus near Scherzer, astigmatism nulled."""
    tem = tk.connect(); tem.set(kV=200)
    res = {}
    for seed in seeds:
        info = tem.challenge("tem-focus-stig", seed=seed)
        target = float(info["target"]["df_true_nm"]); mis = tem.reveal()["hidden"]["mis"]
        _null(tem, mis)
        rows = []
        for d in np.arange(-30, 30.01, 0.5):
            knob = target - mis["df"] + d
            if abs(knob) > 149:
                continue
            tem.set(defocus_nm=knob)
            r = tem.analyze("fit_ctf")["result"]
            rows.append((round(target + d, 2), r["defocus_nm"], r["astigmatism_nm"], r["score"]))
        res[str(seed)] = rows
        tem.end_challenge()
    json.dump(res, open(out, "w"))
    a = np.array(res[str(seeds[0])])
    print("points", len(a), "| fit minus true: min", round(float((a[:, 1] - a[:, 0]).min()), 2), "max", round(float((a[:, 1] - a[:, 0]).max()), 2))


def astig(seeds, out):
    """fit_ctf's astigmatism vector for a known TRUE residual vector, at and beside the target defocus."""
    tem = tk.connect(); tem.set(kV=200)
    rows = []
    for seed in seeds:
        info = tem.challenge("tem-focus-stig", seed=seed)
        target = float(info["target"]["df_true_nm"]); mis = tem.reveal()["hidden"]["mis"]
        for d in (0.0, -1.0, 1.0):
            tem.set(defocus_nm=target - mis["df"] + d)
            for tx in (-0.6, -0.3, 0.0, 0.3, 0.6):
                for ty in (-0.6, -0.3, 0.0, 0.3, 0.6):
                    _null(tem, mis, tx, ty)
                    r = tem.analyze("fit_ctf")["result"]; th = math.radians(2 * r["astigmatism_deg"])
                    rows.append((seed, d, tx, ty, r["astigmatism_nm"] * math.cos(th), r["astigmatism_nm"] * math.sin(th), r["defocus_nm"]))
        tem.end_challenge()
    json.dump(rows, open(out, "w"))
    R = np.array(rows); S = R[R[:, 1] == 0.0]; X = np.c_[S[:, 2], S[:, 3], np.ones(len(S))]
    cx = np.linalg.lstsq(X, S[:, 4], rcond=None)[0]; cy = np.linalg.lstsq(X, S[:, 5], rcond=None)[0]
    print("at target: fit_x = %+.3f tx %+.3f ty %+.3f ; fit_y = %+.3f tx %+.3f ty %+.3f" % (*cx, *cy))


if __name__ == "__main__":
    {"curve": curve, "astig": astig}[sys.argv[1]]([int(s) for s in sys.argv[2].split(",")], sys.argv[3])
