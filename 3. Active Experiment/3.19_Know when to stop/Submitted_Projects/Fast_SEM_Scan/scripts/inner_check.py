"""Inner-model check (next-steps doc, P1.1).

For each outer fold (held-out specimen S, training specimens A and B), the reliability
check is fitted on cross-fitted predictions of the 8 training regions: inner_A on B's
regions and inner_B on A's regions (PREREGISTRATION.md section 7). This script reports
how large those errors are, per view, next to the outer models' held-out error from E1,
to see whether a risk model fitted on them will be badly calibrated for the outer model.

Reads only cached fractions (meta.json) and training-specimen labels per fold. Fits nothing,
chooses nothing. Writes results/inner_check/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
CACHE = ROOT / "cache" / "probs"
OUT = ROOT / "results" / "inner_check"
SPECIMENS = ["AsCast", "Q980_0h_WC", "Q980_9h_AC"]
VIEWS = ["bse_low", "se_low", "bse_high", "se_high"]
SEED = 0


def reference_fraction(roi: str) -> float:
    return float(np.load(DATA / "labels" / f"{roi}.npy").astype(bool).mean())


def inner_entries(specimen: str) -> dict:
    meta = json.loads((CACHE / f"inner_{specimen}" / f"seed{SEED}" / "meta.json").read_text())
    assert meta["training_rois"] and all(r.startswith(specimen) for r in meta["training_rois"])
    return meta["entries"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for held_out in SPECIMENS:
        a, b = [s for s in SPECIMENS if s != held_out]
        for model_spec, target_spec in ((a, b), (b, a)):
            for key, e in inner_entries(model_spec).items():
                if not e["roi"].startswith(target_spec):
                    continue
                ref = reference_fraction(e["roi"])
                rows.append({
                    "outer_fold": f"outer_{held_out}", "inner_model": f"inner_{model_spec}",
                    "roi": e["roi"], "view": e["view"], "predicted": e["fraction_p50"], "reference": ref,
                    "signed_error_pp": 100 * (e["fraction_p50"] - ref),
                    "error_pp": 100 * abs(e["fraction_p50"] - ref),
                })
    inner = pd.DataFrame(rows)
    assert len(inner) == 3 * 8 * 4, len(inner)
    inner.to_csv(OUT / "inner_crossfit_errors.csv", index=False)

    outer = pd.read_csv(ROOT / "results" / "e1" / "roi_results.csv")
    outer = outer[outer.seed == SEED]

    lines = ["# Inner-model check (seed 0)", "",
             "Cross-fitted error on each fold's 8 training regions (what the reliability check is fitted on) "
             "next to the outer model's held-out error on that fold's 4 regions (E1). Plain means over regions, pp.", "",
             "| Fold | View | Inner MAE (8) | Inner max | Inner >5 pp | Inner >2 pp | Outer MAE (4) | Outer max | Ratio inner/outer |",
             "|---|---|---|---|---|---|---|---|---|"]
    for fold in [f"outer_{s}" for s in SPECIMENS]:
        for v in VIEWS:
            i = inner[(inner.outer_fold == fold) & (inner.view == v)].error_pp
            o = outer[(outer.fold == fold) & (outer.view == v)].error_pp
            lines.append(f"| {fold} | {v} | {i.mean():.2f} | {i.max():.2f} | {(i > 5).sum()}/8 | {(i > 2).sum()}/8 "
                         f"| {o.mean():.2f} | {o.max():.2f} | {i.mean() / o.mean():.1f}x |")
    lines += ["", "Per inner model, bse_low, signed error (pp):", ""]
    sub = inner[inner.view == "bse_low"].drop_duplicates(["inner_model", "roi"])
    for m, g in sub.groupby("inner_model"):
        lines.append(f"- {m}: " + ", ".join(f"{r.roi} {r.signed_error_pp:+.1f}" for r in g.itertuples()))
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
