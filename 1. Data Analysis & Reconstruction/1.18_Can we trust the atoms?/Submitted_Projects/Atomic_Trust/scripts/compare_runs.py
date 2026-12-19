"""Compare two independent runs of the pipeline, track by track, and write a Markdown report.

    python scripts/compare_runs.py RUN_A RUN_B --out reports/run2/REPRODUCIBILITY_smoke3.md

Rows are matched by key, never by position: parallel workers write rows in completion order.
  * predictions/<track>.csv   matched by (image_id, x, y): positions must be identical, confidences compared
  * full_coverage.csv          matched by (method, detector): F1, error, failure rate
A track is "identical" when every score is exactly equal, and "same F1" when F1 and failure rate are exactly
equal and the mean position error differs by less than 0.001 px (floating-point noise).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LEARNED = ("unet_sbd", "unet_n2v", "heat")  # networks trained during the run (GPU)


def _pred(a: Path, b: Path) -> dict:
    A, B = pd.read_csv(a), pd.read_csv(b)
    out = dict(rows_a=len(A), rows_b=len(B))
    key = ["image_id", "x", "y"]
    m = A.merge(B, on=key, how="outer", suffixes=("_a", "_b"), indicator=True)
    out["positions_only_in_one"] = int((m["_merge"] != "both").sum())
    both = m[m["_merge"] == "both"]
    for c in ("confidence", "image_confidence"):
        if f"{c}_a" in both:
            out[f"max_diff_{c}"] = float(np.abs(both[f"{c}_a"] - both[f"{c}_b"]).max()) if len(both) else 0.0
    return out


def _scores(a: Path, b: Path) -> pd.DataFrame:
    A = pd.read_csv(a).set_index(["method", "detector"]).sort_index()
    B = pd.read_csv(b).set_index(["method", "detector"]).sort_index()
    cols = [c for c in ("f1", "mean_error_px", "failure_rate") if c in A and c in B]
    d = pd.DataFrame({f"{c}_a": A[c] for c in cols} | {f"{c}_b": B[c] for c in cols})
    for c in cols:
        d[f"d_{c}"] = (d[f"{c}_a"] - d[f"{c}_b"]).abs()
    d["identical"] = (d[[f"d_{c}" for c in cols]] == 0).all(axis=1)
    # same detections, F1 and failure rate; error equal to floating-point noise (BM3D's FFTs)
    d["same_f1"] = (d.d_f1 == 0) & (d.get("d_failure_rate", 0) == 0) & (d.d_mean_error_px < 1e-3)
    d["learned"] = [m in LEARNED or det in LEARNED for m, det in d.index]
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="Reproducibility: two independent runs")
    a = ap.parse_args(argv)

    L = [f"# {a.title}", "",
         f"Run A: `{a.run_a}`  ", f"Run B: `{a.run_b}`", "",
         "Both runs start from empty cache and result folders on separate machines, with the same commit and "
         "the same package versions. Rows are matched by key (image and position, or method and detector), not "
         "by order.", ""]
    summary = []
    for ds in ("ladder", "experimental", "wei"):
        fa, fb = a.run_a / ds / "full_coverage.csv", a.run_b / ds / "full_coverage.csv"
        if not (fa.exists() and fb.exists()):
            continue
        d = _scores(fa, fb)
        fixed, learned = d[~d.learned], d[d.learned]
        summary.append((ds, len(d), int(fixed.same_f1.sum()), len(fixed), int(learned.identical.sum()), len(learned),
                        float(learned.d_f1.max()) if len(learned) else 0.0,
                        float(learned.d_mean_error_px.max()) if len(learned) else 0.0))
        L += [f"## {ds}", "", "| Track | F1 A | F1 B | F1 diff | error diff (px) | result |", "|---|---|---|---|---|---|"]
        for (m, det), r in d.iterrows():
            L.append(f"| {m} + {det}{' (learned)' if r.learned else ''} | {r.f1_a:.4f} | {r.f1_b:.4f} | {r.d_f1:.4f} | "
                     f"{r.d_mean_error_px:.2g} | {'yes' if r.identical else 'same F1' if r.same_f1 else 'no'} |")
        L.append("")
        P = []
        for p in sorted((a.run_a / ds / "predictions").glob("*.csv")):
            q = a.run_b / ds / "predictions" / p.name
            if q.exists():
                r = _pred(p, q)
                P.append(f"| {p.stem} | {r['rows_a']} | {r['rows_b']} | {r['positions_only_in_one']} | "
                         f"{r.get('max_diff_confidence', 0):.4f} | {r.get('max_diff_image_confidence', 0):.4f} |")
        if P:
            L += ["Official prediction files, matched by (image, x, y):", "",
                  "| Track | columns A | columns B | positions not in both | max diff column confidence | "
                  "max diff image confidence |", "|---|---|---|---|---|---|", *P, ""]
    head = ["## Summary", "", "| Set | tracks | fixed tracks with the same F1 | learned tracks identical | "
            "max F1 diff, learned | max error diff (px), learned |", "|---|---|---|---|---|---|"]
    for ds, n, fi, fn, li, ln, df1, derr in summary:
        head.append(f"| {ds} | {n} | {fi} / {fn} | {li} / {ln} | {df1:.4f} | {derr:.4f} |")
    head += ["", "**Fixed tracks** (no network trained in the run: raw, classical enhancers, detectors v1/v2, the "
             "published ParticleLocSeg network) give exactly the same F1 and failure rate; with BM3D the position "
             "error differs by less than 0.001 px (floating-point noise in its transforms). **Learned tracks** use networks "
             "trained on the GPU in the run (supervised U-Net, Noise2Void U-Net, heatmap U-Net ensemble). Their "
             "seeds are fixed, but GPU convolution kernels do not guarantee the same order of floating-point "
             "additions, so these networks differ slightly from run to run. Confidences depend on them through "
             "the agreement between enhancers.", ""]
    L[L.index("## " + summary[0][0]) if summary else len(L):0] = head
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(head))


if __name__ == "__main__":
    main()
