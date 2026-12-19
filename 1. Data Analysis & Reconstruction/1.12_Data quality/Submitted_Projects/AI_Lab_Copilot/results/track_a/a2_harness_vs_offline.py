"""A2 diagnosis: does the streaming detector equal the offline path, and how do official clean scans score?

Run from the repo root: python results/track_a/a2_harness_vs_offline.py
"""
from __future__ import annotations

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from copilot.official import scoring  # first: sets the DLL folder
from copilot.detect import tip_event as te
from copilot.features.build import load
from copilot.features.lines import measure_scan
from copilot.official import datasets


def stream(trace: np.ndarray, retrace: np.ndarray, px: float) -> np.ndarray:
    """p_deg per line from the detector class the harness uses."""
    det = te.TipEventDetector({"pixel_size_nm": px, "n_columns": trace.shape[1]})
    return np.array([det.step(y, trace[y], retrace[y])[0] for y in range(trace.shape[0])])


def offline(trace: np.ndarray, retrace: np.ndarray, px: float) -> np.ndarray:
    """p_deg per line the way train.run computes it, from float32 measurements."""
    model = te.load_model()
    X = te.temporal_scan(measure_scan(trace, retrace, px).astype(np.float32), px)
    return te.accumulate(te.predict(X, model["det"])[:, 0], X[:, 3] > 0, model["smooth"])


def tune_job(i: int) -> tuple[int, float, float]:
    """Entry i of list tune: max |stream - offline| and final stream p_deg."""
    lab = datasets.label("tune", i)
    scan = datasets.generate(lab)
    p = stream(scan["height_trace"], scan["height_retrace"], float(lab["pixel_size_nm"]))
    return i, float(np.abs(p - offline(scan["height_trace"], scan["height_retrace"], lab["pixel_size_nm"])).max()), p[-1]


def official_job(job: tuple[str, dict]) -> dict:
    """One official scan: stream against offline, max p_deg, and what kind of scan it is."""
    split, entry = job
    trace, retrace, info = scoring.load_scan(entry)
    px = float(info["pixel_size_nm"])
    p = stream(trace, retrace, px)
    lab = entry["labels"]
    return {"split": split, "cls": lab["degradation_class"], "px": px, "shape": trace.shape,
            "kind": f"{lab.get('sample_category')}/{lab.get('sample_source')}/{lab.get('confounders')}",
            "diff": float(np.abs(p - offline(trace, retrace, px)).max()), "pmax": float(p[-1]),
            "sigma": float(np.median(np.abs(trace - retrace)))}


if __name__ == "__main__":
    F, vis, labels = load("tune")
    model = te.load_model()
    picks = list(range(0, 600, 30))
    with ProcessPoolExecutor(10) as pool:
        tune = list(pool.map(tune_job, picks))
        jobs = [(s, e) for s in ("train", "val") for e in scoring.load_entries(s)]
        off = list(pool.map(official_job, jobs))
    # stored-feature path (what training saw) against the stream, on the same entries
    worst = 0.0
    for i, d, last in tune:
        X = te.temporal_scan(F[i], float(labels[i]["pixel_size_nm"]))
        stored = te.accumulate(te.predict(X, model["det"])[:, 0], X[:, 3] > 0, model["smooth"])[-1]
        worst = max(worst, abs(stored - last))
    print(f"tune, {len(tune)} entries: max |stream - offline| {max(d for _, d, _ in tune):.2e}, "
          f"final p_deg against stored features {worst:.2e}")
    print(f"official, {len(off)} scans: max |stream - offline| {max(r['diff'] for r in off):.2e}")
    print("label keys:", sorted(jobs[0][1]["labels"].keys()))

    def show(title: str, values: list[float]) -> None:
        v = np.sort(np.array(values))
        if v.size:
            print(f"  {title}: n {v.size}, median {np.median(v):.3f}, 90 % {np.quantile(v, 0.9):.3f}, "
                  f"max {v[-1]:.4f}, reach 0.894: {(v >= 0.894).mean():.2f}")

    print("clean scans, max p_deg:")
    Fc, _, labc = load("clean_calib")
    ours = defaultdict(list)
    for i in range(500, 1000):
        X = te.temporal_scan(Fc[i], float(labc[i]["pixel_size_nm"]))
        p = te.accumulate(te.predict(X, model["det"])[:, 0], X[:, 3] > 0, model["smooth"])[-1]
        ours[(labc[i]["pixel_size_nm"], f"{labc[i].get('sample_category')}/{labc[i].get('sample_source')}")].append(p)
    for key in sorted(ours):
        show(f"ours clean_calib {key}", ours[key])
    groups = defaultdict(list)
    for r in off:
        if r["cls"] == 0:
            groups[(r["px"], r["kind"].rsplit("/", 1)[0])].append(r["pmax"])
    for key in sorted(groups, key=str):
        show(f"official {key}", groups[key])
    print("official clean scans, highest first (split, px, kind, shape, |trace-retrace| median, p):")
    for r in sorted((r for r in off if r["cls"] == 0), key=lambda r: -r["pmax"])[:12]:
        print(f"  {r['split']} {r['px']:g} {r['kind']} {r['shape']} {r['sigma']:.3f} {r['pmax']:.4f}")
