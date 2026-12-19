"""A2 quick check: does adding the official train scans to the fitting set move the official val numbers?

Run from the repo root: python results/track_a/a2_quick_official.py
Does not touch model_v1.npz. Val numbers are offline (equal to the harness, see a2_harness_vs_offline.py).
ponytail: official scans have no visibility truth, so "visible" is line >= first_observable_line; and they are
repeated REPEAT times instead of weighted. Good enough for a yes/no answer.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from copilot.official import scoring  # first: sets the DLL folder
from copilot.detect import tip_event as te
from copilot.detect import train
from copilot.features.build import load
from copilot.features.lines import measure_scan

REPEAT = 10


def measure(entry: dict) -> np.ndarray:
    """Measurements (n_lines, n_features) float32 of one official scan."""
    trace, retrace, info = scoring.load_scan(entry)
    return measure_scan(trace, retrace, float(info["pixel_size_nm"])).astype(np.float32)


def pseudo_vis(lab: dict, n: int) -> np.ndarray:
    """1 nm from the first observable line on, else 0."""
    vis = np.zeros(n, np.float32)
    if lab["degradation_class"] and lab["first_observable_line"] >= 0:
        vis[lab["first_observable_line"]:] = 1.0
    return vis


def report(title: str, model: dict, Fv: np.ndarray, labv: list[dict], tau_ours: float) -> None:
    """Val numbers with tau from the val clean scans, and with a tau from our own clean scans."""
    p, final = train.run(Fv, labv, model)
    clean = np.array([lab["degradation_class"] == 0 for lab in labv])
    print(train.describe(train.evaluate(p, final, labv, train.calibrate(p[clean])), f"{title}, tau from val"))
    print(train.describe(train.evaluate(p, final, labv, tau_ours), f"{title}, tau from clean_calib 500..999"))
    for src in ("analytic", "SimuScan", "afMLevel"):
        sel = np.array([lab["sample_source"] == src for lab in labv])
        print(f"  {src}: clean max p_deg {np.round(np.sort(p[sel & clean].max(axis=1)), 3).tolist()}")


def tau_ours(model: dict, Fc: np.ndarray, labc: list[dict]) -> float:
    return train.calibrate(train.run(Fc, labc, model)[0])


if __name__ == "__main__":
    ent = {s: scoring.load_entries(s) for s in ("train", "val")}
    with ProcessPoolExecutor(10) as pool:
        Ft = np.stack(list(pool.map(measure, ent["train"])))
        Fv = np.stack(list(pool.map(measure, ent["val"])))
    labt = [e["labels"] for e in ent["train"]]
    labv = [e["labels"] for e in ent["val"]]
    vist = np.stack([pseudo_vis(lab, Ft.shape[1]) for lab in labt])
    F, vis, labels, Fc, labc = train._data()
    print(f"ours {len(labels)} scans, official train {len(labt)}, val {len(labv)}", flush=True)

    base = te.load_model()
    report("stored model", base, Fv, labv, tau_ours(base, Fc, labc))
    other = np.array([lab["sample_source"] != "analytic" for lab in labt])
    for title, sel in (("+ official train, all 150", np.ones(len(labt), bool)),
                       ("+ official train, the 18 non-analytic", other)):
        idx = np.tile(np.flatnonzero(sel), REPEAT)
        model = train.fit(np.concatenate([F, Ft[idx]]), np.concatenate([vis, vist[idx]]),
                          labels + [labt[i] for i in idx])
        model["smooth"] = base["smooth"]
        report(f"{title} x{REPEAT}", model, Fv, labv, tau_ours(model, Fc, labc))
        sys.stdout.flush()
