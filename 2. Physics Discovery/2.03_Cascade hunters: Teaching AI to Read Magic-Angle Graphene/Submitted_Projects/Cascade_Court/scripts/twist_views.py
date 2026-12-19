"""Data for "One twist, three views": the theory cascade at each grid twist angle, for the page's theta slider.

One family of the IPT grid with every angle present (w0/w1 = 0.8, eps = 6), rendered as the microscope would show
it at the challenge's 'easy' resolution, on fillings -3.9..3.9 (step 0.1) and energies -50..50 meV (step 1 meV),
stored as 8-bit images (each map scaled to its own 1st-99th percentile).

    python scripts/twist_views.py --out results/twist_views.json
"""
import argparse, base64, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cascade_hunters.io import theory_index, load_theory
from court.library import VARIANTS, render_rows

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=6.0)
    ap.add_argument("--w0w1", type=float, default=0.8)
    ap.add_argument("--out", default=str(ROOT / "results" / "twist_views.json"))
    a = ap.parse_args()
    nu = np.round(np.arange(-3.9, 3.9001, 0.1), 2)
    E = np.arange(-50.0, 50.001, 1.0)
    easy = next(v for v in VARIANTS if v["name"] == "easy")
    rows = [r for r in theory_index() if abs(r["eps"] - a.eps) < 1e-6 and abs(r["w0w1"] - a.w0w1) < 1e-6]
    rows.sort(key=lambda r: r["theta"])
    maps = []
    for r in rows:
        c = load_theory(r["name"])
        R = render_rows(c, easy, E)                                     # (n_rows, nE)
        idx = np.abs(np.asarray(c.nu)[None, :] - nu[:, None]).argmin(1)
        M = R[idx].T                                                    # (nE, n_nu): energy up, filling across
        lo, hi = np.percentile(M, [1, 99])
        q = np.clip(np.round((M - lo) / (hi - lo + 1e-12) * 255), 0, 255).astype(np.uint8)
        maps.append(dict(name=r["name"], theta=float(r["theta"]), b64=base64.b64encode(q.tobytes()).decode()))
        print(r["name"], M.shape, flush=True)
    out = dict(eps=a.eps, w0w1=a.w0w1, nu=nu.tolist(), E=E.tolist(), variant="easy", maps=maps)
    Path(a.out).write_text(json.dumps(out))
    print(f"wrote {a.out}: {len(maps)} maps")


if __name__ == "__main__":
    main()
