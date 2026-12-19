"""Do the 14 high-mag footprints follow a regular acquisition layout?

Montage-style acquisitions put tomograms on a near-regular grid. If the reliable footprints do,
the grid predicts where the others should be. Fits a 2D lattice (origin + two basis vectors)
to the reliable centres, then reports each tomogram's distance to the nearest unused node.

    python scripts/layout_analysis.py --joint results/joint_final_isonet/results.json --out results/improvements/layout
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HIGH_SHAPE = (68, 552, 552)
NM = 4.0


def ts(name: str) -> str:
    m = re.search(r"ts_(\d+)", name)
    return m.group(1) if m else name


def centre(M) -> np.ndarray:
    c = np.r_[(np.array(HIGH_SHAPE) - 1) / 2, 1]
    return (np.asarray(M) @ c)[:3]


def lattice_fit(P: np.ndarray):
    """Best lattice through points P (n,2): try basis pairs from pairwise differences."""
    D = [P[j] - P[i] for i, j in itertools.permutations(range(len(P)), 2)]
    D = [d for d in D if np.linalg.norm(d) > 20]
    D.sort(key=np.linalg.norm)
    best = None
    for a, b in itertools.combinations(D[:40], 2):
        B = np.stack([a, b], 1)
        if abs(np.linalg.det(B)) < 0.3 * np.linalg.norm(a) * np.linalg.norm(b):
            continue
        Binv = np.linalg.inv(B)
        o = P[0]
        idx = np.rint((P - o) @ Binv.T)
        o = (P - idx @ B.T).mean(0)
        idx = np.rint((P - o) @ Binv.T)
        res = np.linalg.norm(P - (o + idx @ B.T), axis=1)
        if len({tuple(i) for i in idx}) < len(P):
            continue  # two footprints on one node
        cost = np.sqrt(np.mean(res ** 2)) + 0.002 * abs(np.linalg.det(B)) ** 0.5  # prefer fine lattices only if they fit
        if best is None or cost < best[0]:
            best = (cost, o, B, idx, res)
    return best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--joint", required=True)
    p.add_argument("--peaks", default=None, help="optional learned_synthetic_peaks.json for extra 006/008 candidates")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {ts(k): v for k, v in json.loads(Path(args.joint).read_text()).items()}
    C = {k: centre(v["matrix"]) for k, v in res.items()}
    lab = {k: v["reliability"] for k, v in res.items()}
    rel = sorted(k for k in res if lab[k] == "reliable")
    P = np.array([C[k][1:] for k in rel])
    nn = {k: min(np.linalg.norm(C[k][1:] - C[j][1:]) for j in res if j != k) for k in res}
    fit = lattice_fit(P)
    lines = ["# Footprint layout", "", "nearest-neighbour centre distance (medium px): " +
             ", ".join(f"ts_{k} {nn[k]:.0f}" for k in sorted(res)), ""]
    rows = []
    if fit is None:
        lines.append("no lattice fits the reliable centres without two on one node")
    else:
        _, o, B, idx, r = fit
        rms = float(np.sqrt(np.mean(r ** 2)))
        lines += [f"lattice from the {len(rel)} reliable centres: basis {B[:, 0].round(1)} and {B[:, 1].round(1)} px, "
                  f"RMS residual {rms:.1f} px ({NM * rms:.0f} nm)",
                  f"(a high-mag footprint is about {HIGH_SHAPE[1] * 0.275:.0f} px across; a residual well under that "
                  "means the layout is regular)", ""]
        used = {tuple(i) for i in idx}
        Binv = np.linalg.inv(B)
        for k in sorted(res):
            y = C[k][1:]
            i = np.rint((y - o) @ Binv.T)
            node = o + B @ i
            rows.append({"ts": k, "label": lab[k], "centre_yx": f"{y[0]:.0f}, {y[1]:.0f}", "node": tuple(int(v) for v in i),
                         "dist_to_node_px": float(np.linalg.norm(y - node)),
                         "node_taken_by_reliable": tuple(i) in used and k not in rel})
        free = [o + B @ np.array(n) for n in itertools.product(range(-4, 5), repeat=2) if n not in used]
        free = [f for f in free if 0 <= f[0] < 1122 and 0 <= f[1] < 1122]
        lines.append(f"free lattice nodes inside the medium image: {len(free)}")
        if args.peaks and Path(args.peaks).exists():
            pk = json.loads(Path(args.peaks).read_text())
            for k in ("006", "008"):
                if k in pk:
                    for ch, cands in pk[k].items():
                        for c in cands[:3]:
                            y = np.array(c[:2], float)
                            d = min(np.linalg.norm(y - f) for f in free) if free else np.nan
                            lines.append(f"- ts_{k} {ch} peak {y.round(0)} score {c[2]:.1f}: {d:.0f} px to nearest free node")
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(out / "layout.csv", index=False)
        lines += ["", "```\n" + df.to_string(index=False, float_format="%.1f") + "\n```"]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
