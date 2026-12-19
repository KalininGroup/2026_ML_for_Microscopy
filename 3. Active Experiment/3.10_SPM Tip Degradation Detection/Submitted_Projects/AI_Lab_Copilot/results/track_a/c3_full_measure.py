"""Step 2 of the agreed track A plan: what does the catastrophic "vanish" detector add beyond the no-gate trees?

Run from the repo root:  F:/Anaconda/envs/microhack/python.exe results/track_a/c3_full_measure.py
Evidence of `c3_vanish` on full tune (600), tune_sparse (600), the held-back clean halves
(clean_calib 1500..2999, clean_sparse 750..1499: never used for fitting) and official val (50); cached in
../HackathonNSF_ext/copilot_data/c3_full_evidence.npz. Tree scores of the stored model come from
probe_info_weight.npz (same scans), pooled without the gate (`tip_event.accumulate`).
Tree tau: rule of a2_smooth_choice.py (median over 300 draws of the highest of 10 held-back clean scans, 7
analytic + 3 sparse). Catastrophic threshold: just above the highest held-back clean scan; tail check: threshold
from one half of the clean scans, alarms counted on the other half.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # first: sets the DLL folder

import numpy as np

from copilot.detect import tip_event as te
sys.path.insert(0, str(Path(__file__).resolve().parent))
from c3_vanish import scan_evidence
from copilot.features.build import DATA

CACHE = DATA / "c3_full_evidence.npz"
SETS = {"tune": range(600), "tune_sparse": range(600), "clean_calib": range(1500, 3000),
        "clean_sparse": range(750, 1500)}


def generated(arg: tuple[str, int]) -> np.ndarray:
    from copilot.official import datasets
    scan = datasets.generate(datasets.label(*arg))
    return scan_evidence(scan["height_trace"], scan["height_retrace"]).astype(np.float32)


def official(entry: dict) -> np.ndarray:
    t, r, _ = scoring.load_scan(entry)
    return scan_evidence(t, r).astype(np.float32)


def build() -> None:
    out = {}
    with ProcessPoolExecutor(10) as pool:
        for name, idx in SETS.items():
            out[name] = np.stack(list(pool.map(generated, [(name, i) for i in idx], chunksize=8)))
            print(name, out[name].shape, flush=True)
        out["val"] = np.stack(list(pool.map(official, scoring.load_entries("val"))))
    np.savez(CACHE, **out)


def hits(P: np.ndarray, thr: float) -> np.ndarray:
    """First line with P >= thr per scan, -1 if never."""
    return np.where(P[:, -1] >= thr, np.argmax(P >= thr, axis=1), -1)


def summary(h: np.ndarray, labs: list[dict]) -> str:
    cls = np.array([lab["degradation_class"] for lab in labs])
    on = np.array([lab["onset_line"] for lab in labs])
    d = cls > 0
    hd, od = h[d], on[d]
    lat = np.where(hd >= od, hd - od, 1024 - od)
    per = " ".join(f"{int((hd[cls[d] == c] >= od[cls[d] == c]).sum())}/{int((cls == c).sum())}" for c in (1, 2, 3, 4))
    return (f"clean alarms {int((h[~d] >= 0).sum())}/{int((~d).sum())}, missed {int((hd < 0).sum())}/{int(d.sum())}, "
            f"premature {int(((hd >= 0) & (hd < od)).sum())}, latency median {np.median(lat):.0f} mean {lat.mean():.0f}"
            f" | valid per class 1-4 {per}")


def main() -> None:
    if not CACHE.exists():
        build()
    E = dict(np.load(CACHE))
    b = np.load(DATA / "probe_info_weight.npz")
    L = json.loads(str(b["labels"]))
    smooth = te.load_model()["smooth"]
    T = {k: np.stack([te.accumulate(s.astype(np.float64), smooth) for s in b[f"{k}_s"]]) for k in L}
    C = {k: np.maximum.accumulate(np.where(np.arange(e.shape[1]) >= te.FIRST_LINE, e, 0.0), axis=1)
         for k, e in E.items()}
    for k in L:
        assert C[k].shape == T[k].shape, k

    # sanity against the probe cache: same evidence on val (probe: vanish * clip(n_struct_prev / 300))
    c3 = np.load(DATA / "c3_nextline_signals.npz")
    names = json.loads(str(c3["names"]))
    x = c3["val_x"].astype(float)
    ns = x[..., names.index("n_struct")]
    ref = x[..., names.index("vanish")] * np.clip(np.concatenate([ns[:, :1], ns[:, :-1]], 1) / 300, 0, 1)
    print(f"max |evidence - probe| on val lines >= 103: {np.abs(E['val'][:, 103:] - ref[:, 103:]).max():.2e}")

    src = np.array([lab["sample_source"] == "analytic" for lab in L["clean_calib"] + L["clean_sparse"]])
    rng = np.random.default_rng(0)
    draws = [np.r_[rng.choice(np.flatnonzero(src), 7, replace=False), rng.choice(np.flatnonzero(~src), 3, replace=False)]
             for _ in range(300)]
    top = np.r_[T["clean_calib"][:, -1], T["clean_sparse"][:, -1]]
    tau = float(np.median([np.nextafter(top[d].max(), 2) for d in draws]))
    ctop = np.r_[C["clean_calib"][:, -1], C["clean_sparse"][:, -1]]
    order = np.sort(ctop)[::-1]
    print(f"tree tau (no gate) {tau:.4f}; catastrophic: highest held-back clean scores {np.round(order[:5], 4)}")
    cthr = float(np.nextafter(order[0], 2))
    half = rng.permutation(ctop.size)
    a, z = half[: ctop.size // 2], half[ctop.size // 2:]
    print(f"tail check: thr from half A {ctop[a].max():.4f} -> alarms on half B {int((ctop[z] > ctop[a].max()).sum())}"
          f"/{z.size}; from half B {ctop[z].max():.4f} -> alarms on half A {int((ctop[a] > ctop[z].max()).sum())}/{a.size}")

    for thr in (cthr,):
        print(f"\n== catastrophic threshold {thr:.4f}")
        for k in ("tune", "tune_sparse", "val"):
            ht, hc = hits(T[k], tau), hits(C[k], thr)
            both = np.where((ht >= 0) & (hc >= 0), np.minimum(ht, hc), np.maximum(ht, hc))
            on = np.array([lab["onset_line"] for lab in L[k]])
            d = np.array([lab["degradation_class"] for lab in L[k]]) > 0
            only = d & (hc >= on) & ((ht < 0) | (ht < on))  # cat gives a valid hit the trees miss or call early
            earlier = d & (hc >= on) & (ht >= on) & (hc < ht)
            cprem = d & (hc >= 0) & (hc < on)
            print(f"{k:11} trees : {summary(ht, L[k])}")
            print(f"{k:11} cat   : {summary(hc, L[k])}")
            print(f"{k:11} OR    : {summary(both, L[k])}")
            print(f"{k:11} cat adds {int(only.sum())} valid hits where the trees miss / fire early; earlier on "
                  f"{int(earlier.sum())} (by {np.median((ht - hc)[earlier]) if earlier.any() else 0:.0f} lines median); "
                  f"cat premature on {int(cprem.sum())} damaged scans")


if __name__ == "__main__":
    main()
