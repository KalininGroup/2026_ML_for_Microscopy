"""Depth posterior from the depth-scan curves: how sure is each depth, as a probability.

Each depth scan holds J(z), the 3D objective along the depth axis with everything else fixed.
p(z) ~ exp((J(z) - max J) / T). The temperature T is calibrated, not guessed: for each T we
take the 90% credible interval on IsoNet and count how often the raw and deconvolved depths
of the reliable tomograms fall inside it; the smallest T with >= 90% coverage is used.

Reports per tomogram: the posterior modes and their probabilities, the 90% interval (nm),
and the probability that the depth is within 2 voxels (8 nm) of the joint-fit depth.

    python scripts/depth_posterior.py --out results/improvements/depth_posterior
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

NM = 4.0
SETS = ("isonet", "raw", "deconv")


def ts(name: str) -> str:
    m = re.search(r"ts_(\d+)", name)
    return m.group(1) if m else name


def curve(rec: dict, key: str) -> tuple[np.ndarray, np.ndarray, float]:
    z = np.asarray(rec["z"], float)
    J = np.full(len(z), -np.inf)
    zfit = None
    for name, h in rec["hyps"].items():
        c = np.array([np.nan if v is None else v for v in h["curves"][key]], float)
        J = np.fmax(J, np.where(np.isfinite(c), c, -np.inf))
        if name == "final" or zfit is None:
            zfit = h["z_fit"]
    return z, J, zfit


def posterior(J: np.ndarray, T: float) -> np.ndarray:
    p = np.exp((J - J[np.isfinite(J)].max()) / T)
    p[~np.isfinite(p)] = 0
    return p / p.sum()


def interval(z, p, level=0.9):
    order = np.argsort(p)[::-1]  # highest-density set
    keep = order[: np.searchsorted(np.cumsum(p[order]), level) + 1]
    return float(z[keep].min()), float(z[keep].max())


def modes(z, p, min_sep=4.0, min_p=0.05):
    """Local maxima of p, each with the mass within +-min_sep/2 voxels."""
    idx = [i for i in range(len(p)) if p[i] > 0 and (i == 0 or p[i] >= p[i - 1]) and (i == len(p) - 1 or p[i] >= p[i + 1])]
    out = []
    for i in sorted(idx, key=lambda i: -p[i]):
        if all(abs(z[i] - m[0]) >= min_sep for m in out):
            mass = float(p[np.abs(z - z[i]) <= min_sep / 2].sum())
            if mass >= min_p:
                out.append((float(z[i]), mass))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--key", default="j_ov", help="curve to use (j_ov: overlap only; j_pad: with the outside term)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scans = {s: {ts(k): v for k, v in json.loads(Path(f"results/depth_scan_{s}/depth_scan.json").read_text()).items()} for s in SETS}
    labels = {k: v["label"] for k, v in scans["isonet"].items()}
    reliable = [k for k, l in labels.items() if l == "reliable"]

    cal = []
    for T in (0.25, 0.5, 1, 2, 4, 8, 16):
        hit = n = 0
        for k in reliable:
            z, J, _ = curve(scans["isonet"][k], args.key)
            lo, hi = interval(z, posterior(J, T))
            for s in ("raw", "deconv"):
                if k in scans[s]:
                    zf = curve(scans[s][k], args.key)[2]
                    hit += lo - 0.25 <= zf <= hi + 0.25
                    n += 1
        cal.append({"T": T, "coverage": hit / max(n, 1), "n": n})
    cal = pd.DataFrame(cal)
    ok = cal[cal.coverage >= 0.9]
    T = float(ok["T"].iloc[0]) if len(ok) else float(cal["T"].iloc[-1])

    rows = []
    for k in sorted(labels):
        z, J, zfit = curve(scans["isonet"][k], args.key)
        pz = posterior(J, T)
        lo, hi = interval(z, pz)
        ms = modes(z, pz)
        others = {s: curve(scans[s][k], args.key)[2] for s in ("raw", "deconv") if k in scans[s]}
        rows.append({"ts": k, "label": labels[k], "z_fit_vox": zfit,
                     "ci90_nm": f"{NM * lo:.0f} to {NM * hi:.0f}", "ci90_width_nm": NM * (hi - lo),
                     "p_within_8nm": float(pz[np.abs(z - zfit) <= 2].sum()),
                     "modes": "; ".join(f"z {m:.1f} (p {q:.2f})" for m, q in ms),
                     "raw_deconv_z": ", ".join(f"{v:.1f}" for v in others.values())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "depth_posterior.csv", index=False)
    md = ["# Depth posterior", "", f"curve: {args.key}; temperature T = {T} (smallest with >= 90% coverage of the",
          "raw / deconvolved depths of the reliable tomograms by the IsoNet 90% interval)", "",
          "```\n" + cal.to_string(index=False) + "\n```", "", "```\n" + df.to_string(index=False, float_format="%.2f") + "\n```", ""]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
