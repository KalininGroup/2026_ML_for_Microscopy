"""Calibrate and judge the curvature error bars (uncertainty_check.py output).

    python scripts/analyse_uncertainty.py --dir results/uncertainty

Calibration (standard benchmark only): T such that the 90% error bar covers the true error of 90%
of the placed synthetic tomograms (true error < 40 nm). Rule under test: reliable stays reliable
only if the calibrated 90% error bar is <= 4 nm. Adoption rules (fixed before the run): on the
harder benchmark no reliable placement more than 4 nm off may remain reliable; on the standard
benchmark at most one correct (<= 4 nm) reliable placement may be demoted; on IsoNet no reliable
tomogram may be demoted (all 9 agree across reconstructions to <= 1.8 nm).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from hackathon_alignment.uncertainty import TOL_NM, apply_uncertainty_check


def load(pattern):
    d = {}
    for f in sorted(glob.glob(pattern)):
        d |= json.loads(Path(f).read_text())
    return d


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/uncertainty")
    a = p.parse_args()
    D = Path(a.dir)
    bench, hard = load(str(D / "bench_shard*.json")), load(str(D / "hard_shard*.json"))
    real = {s: load(str(D / f"{s}.json")) for s in ("isonet", "raw", "deconv")}

    placed = [v for k, v in bench.items() if isinstance(v.get("vs_reference_nm"), (int, float))
              and v["vs_reference_nm"] < 40 and np.isfinite(v["p90_T1_nm"])]
    ratios = np.array([v["vs_reference_nm"] / v["p90_T1_nm"] for v in placed])
    sqrtT = float(np.percentile(ratios, 90))
    T = sqrtT ** 2
    rep = {"T": T, "n_calibration": len(placed)}
    lines = [f"# Curvature error bars\n\nT = {T:.4g} (sqrt T = {sqrtT:.4f}) from {len(placed)} placed standard-benchmark tomograms.\n"]

    def judge(name, d, truth=True):
        rows, out = [], {}
        for k, v in sorted(d.items()):
            p90 = sqrtT * v["p90_T1_nm"]
            lab2 = apply_uncertainty_check(v["label"], p90)
            err = v.get("vs_reference_nm")
            out[k] = {"label": v["label"], "label_checked": lab2, "p90_nm": p90, "error_nm": err}
            rows.append(f"| {k.split('_corrected')[0][-14:]} | {v['label']} | {lab2} | {p90:.1f} | "
                        f"{err if not isinstance(err, float) else round(err, 1)} |")
        lines.append(f"\n## {name}\n\n| tomogram | label | after check | 90% error bar (nm) | {'true error' if truth else 'vs reference'} (nm) |\n|---|---|---|---|---|")
        lines.extend(rows)
        return out

    rb = judge("Standard benchmark", bench)
    rh = judge("Harder benchmark", hard)
    rr = {s: judge(f"Real: {s}", real[s], truth=False) for s in real}

    def cover(r):
        x = [(v["error_nm"], v["p90_nm"]) for v in r.values() if isinstance(v["error_nm"], (int, float)) and v["error_nm"] < 40]
        return sum(e <= q for e, q in x), len(x)

    hard_bad = [k for k, v in rh.items() if v["label_checked"] == "reliable" and v["error_nm"] > TOL_NM]
    bench_demoted = [k for k, v in rb.items() if v["label"] == "reliable" and v["label_checked"] != "reliable"
                     and isinstance(v["error_nm"], (int, float)) and v["error_nm"] <= TOL_NM]
    iso_demoted = [k for k, v in rr["isonet"].items() if v["label"] == "reliable" and v["label_checked"] != "reliable"]
    rules = {"hard: no reliable > 4 nm": not hard_bad, "standard: <= 1 correct reliable demoted": len(bench_demoted) <= 1,
             "IsoNet: no reliable demoted": not iso_demoted}
    rep |= {"coverage_standard": cover(rb), "coverage_hard": cover(rh), "hard_reliable_over_4nm": hard_bad,
            "standard_correct_demoted": bench_demoted, "isonet_demoted": iso_demoted, "rules": rules,
            "pass": all(rules.values()),
            "labels_after": {s: {lab: sum(v["label_checked"] == lab for v in r.values())
                                 for lab in ("reliable", "uncertain", "unreliable")} for s, r in
                             [("isonet", rr["isonet"]), ("raw", rr["raw"]), ("deconv", rr["deconv"]),
                              ("standard", rb), ("hard", rh)]}}
    lines.insert(1, "\n" + "\n".join(f"- {k}: {'PASS' if v else 'FAIL'}" for k, v in rules.items())
                 + f"\n- coverage of the 90% bar: standard {rep['coverage_standard']}, harder {rep['coverage_hard']}\n"
                 + f"- labels after the check: {rep['labels_after']}\n- **{'ADOPTABLE' if rep['pass'] else 'NOT ADOPTABLE'}**\n")
    (D / "report.md").write_text("\n".join(lines) + "\n")
    (D / "report.json").write_text(json.dumps(rep, indent=2))
    print("\n".join(lines[:2]))


if __name__ == "__main__":
    main()
