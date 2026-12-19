"""A6 figure: blunter-tip windows against soft-scene windows (image, tip estimates, statistics).

Run after a6_tip_bench.py (reads its cache):
    PYTHONPATH=. NUMBA_NUM_THREADS=1 F:/Anaconda/envs/microhack/python.exe results/track_a/a6_cases.py
Writes results/track_a/a6_cases.png. Rows: a gradual blunting window (sparse scene, large true radius), a hard
negative (clean sparse scene softening), the clean SimuScan bacteria val scan_val_001 at its alarm, a double tip.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from copilot.official import scoring  # first: sets the DLL folder

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import a6_tip_stats as a6
from a6_tip_bench import CACHE

OUT = Path(__file__).with_name("a6_cases.png")
SHOW = ("dR", "cert_w", "top_res", "curv_sd_d", "open_rev", "lobe_x", "ghost")


def load(name: str) -> dict:
    return pickle.loads((CACHE / f"{name}.pkl").read_bytes())  # own cache (trusted)


def pick() -> list[tuple[str, str, dict]]:
    """(title, scan key, window) of the four cases."""
    res = [r for r in (pickle.loads(p.read_bytes()) for p in sorted(CACHE.glob("*.pkl"))) if "cls" in r]
    out = []
    blunt = [(r, w) for r in res if r["cls"] == 1 and r["source"] == "sparse" and r["px"] == 1.0
             for w in r["windows"] if w["r_true_end"] > 20]
    r, w = max(blunt, key=lambda rw: rw[1]["r_true_end"] * (rw[1]["soft"] > 0.8))
    out.append((f"blunting {r['scan_id']} (true R {w['r_true_end']:.0f} nm)", r, w))
    soft = [(r, w) for r in res if r["cls"] == 0 and r["source"] == "sparse" and r["px"] == 1.0
            for w in r["windows"] if w["win"] == "neg_soft"]
    r, w = min(soft, key=lambda rw: rw[1]["soft"])
    out.append((f"clean, scene softens {r['scan_id']} (ratio {w['soft']:.2f})", r, w))
    v = load("scan_val_001")
    out.append((f"clean SimuScan bacteria scan_val_001 at alarm {v['alarm']}", v, v["windows"][0]))
    dbl = [(r, w) for r in res if r["cls"] == 3 for w in r["windows"]
           if abs(w["lobe_du"] - w["true_du"]) <= 1 and abs(w["lobe_dv"] - w["true_dv"]) <= 1]
    if dbl:
        r, w = max(dbl, key=lambda rw: rw[1]["lobe_x"])
        out.append((f"double tip {r['scan_id']} (true offset {w['true_du']},{w['true_dv']} px)", r, w))
    return out


def scan_rows(r: dict) -> tuple[np.ndarray, np.ndarray]:
    if r["scan_id"].startswith("scan_val"):
        entry = next(e for e in scoring.load_entries("val") if e["scan_id"] == r["scan_id"])
        t, rt, _ = scoring.load_scan(entry)
        return t, rt
    from copilot.official import datasets
    name, i = r["scan_id"].rsplit("_", 1)
    s = datasets.generate(datasets.label(name, int(i)))
    return s["height_trace"], s["height_retrace"]


def main() -> None:
    cases = pick()
    fig, ax = plt.subplots(len(cases), 5, figsize=(22, 4.2 * len(cases)),
                           gridspec_kw={"width_ratios": [3, 3, 1.3, 1.3, 1.6]})
    for row, (title, r, w) in zip(ax, cases):
        t, rt = scan_rows(r)
        s = a6.window_stats(t, rt, w["a"], w["b"], r["px"], keep=True)
        A = s.pop("_arrays")
        for k, (img, lab) in enumerate(((A["R"], f"reference lines {max(0, w['a'] - 256)}-{w['a']}"),
                                         (A["W"], f"window lines {w['a']}-{w['b']}"))):
            lo, hi = np.percentile(A["R"], [1, 99.5])
            row[k].imshow(img, cmap="afmhot", vmin=lo, vmax=hi, aspect="auto")
            row[k].set_title(f"{title}\n{lab}" if k == 0 else lab, fontsize=9)
        px = r["px"]
        h = A["Tw"].shape[0] // 2
        x = np.arange(-h, h + 1) * px
        row[2].plot(x, A["Tr"][h], label=f"old tip (fit {s['r_r']:.0f} nm)")
        row[2].plot(x, A["Tw"][h], label=f"window tip (fit {s['r_w']:.0f} nm)")
        row[2].set_title("tip estimates, fast-axis cut (nm)", fontsize=9)
        row[2].legend(fontsize=7)
        lo = min(A["Gw"].min(), -1)
        row[3].imshow(A["Gw"], cmap="viridis", vmin=max(lo, -A["floor_w"]), vmax=0)
        hg = A["Gw"].shape[0] // 2
        row[3].plot(hg + s["lobe_du"], hg + s["lobe_dv"], "r+", ms=12)
        if "true_du" in w:
            row[3].plot(hg + w["true_du"], hg + w["true_dv"], "wx", ms=10)
        row[3].set_title("42 nm window estimate\n+ found lobe, x true", fontsize=9)
        row[4].axis("off")
        txt = "\n".join(f"{k:10s} {s[k]: .3g}" for k in SHOW)
        txt += f"\nscene ratio {w.get('soft', float('nan')):.2f}\nn tops {s['n_tops_w']} / {s['n_tops_r']}"
        row[4].text(0, 1, txt, va="top", family="monospace", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT, dpi=70)
    print("written", OUT)


if __name__ == "__main__":
    scoring._setup_path()
    main()
