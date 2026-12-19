"""Evaluate survey-frame length tracing against ground truth (implementation).

Surveys the training specimens at low magnification, traces elongated features
with ``measure.survey_lengths``, and compares the traced lengths (and censoring
flags) to the true tube lengths from temtwin's Truth API.

Writes output/results_data/survey_lengths.json.

    python3 archive_code/survey_length_eval.py --cnt-data ~/repositories/cab-ucf/tem_cnt_data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "solution"))

from measure import survey_lengths     # noqa: E402
import agent as A                       # noqa: E402

NM = 1e9


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cnt-data", type=Path, required=True)
    ap.add_argument("--pixels", type=int, default=384)
    ap.add_argument("--surveys", type=int, default=6)
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--samples", nargs="+")
    args = ap.parse_args()

    import temtwin
    paths = sorted((args.cnt_data / "train").glob("S*.toml"), key=lambda p: int(p.stem[1:]))
    if args.samples:
        paths = [p for p in paths if p.stem in args.samples]

    all_lengths, all_censored = [], []
    per_specimen = []
    for p in paths:
        spec = p.read_text()
        scope, truth = temtwin.open(f"train-{p.stem}", samples=[spec], n=args.pixels, seed=args.seed)
        positions = A.fields(args.seed, args.surveys, 1.45e-6)
        segs = []
        for _ in range(args.surveys):
            frame = A.acquire(scope, next(positions), A.SURVEY)
            segs += survey_lengths(frame.data, frame.dx * NM)
        true_lengths = [t["length"] * NM for t in truth.tubes(-1e-6, -1e-6, 1e-6, 1e-6)]
        vis = [s["length_nm"] for s in segs]
        all_lengths += vis
        all_censored += [bool(s["censored"]) for s in segs]
        per_specimen.append({
            "specimen": p.stem, "n_traced": len(segs),
            "median_visible_nm": round(float(np.median(vis)), 1) if vis else None,
            "max_visible_nm": round(float(np.max(vis)), 1) if vis else None,
            "censored_frac": round(float(np.mean([s["censored"] for s in segs])), 2) if segs else None,
            "true_median_nm": round(float(np.median(true_lengths)), 1) if true_lengths else None,
        })
        print(f"{p.stem}: {len(segs)} traced, median {per_specimen[-1]['median_visible_nm']} nm "
              f"(true median {per_specimen[-1]['true_median_nm']} nm)", flush=True)

    out = {
        "description": "Survey-frame length tracing vs ground truth (implementation).",
        "surveys_per_specimen": args.surveys, "seed": args.seed,
        "n_traced": len(all_lengths),
        "median_visible_nm": round(float(np.median(all_lengths)), 1) if all_lengths else None,
        "censored_frac": round(float(np.mean(all_censored)), 3) if all_censored else None,
        "visible_lengths_nm": [round(float(x), 1) for x in all_lengths],
        "censored_flags": all_censored,
        "per_specimen": per_specimen,
    }
    (ROOT / "output" / "results_data" / "survey_lengths.json").write_text(
        json.dumps(out, indent=2) + "\n")
    print(f"\nTraced {out['n_traced']} segments; median visible "
          f"{out['median_visible_nm']} nm; {out['censored_frac']*100:.0f}% censored")
    # Compare to the old high-mag ~18 nm visible-segment median.
    print("(legacy high-mag visible-segment median was ~18 nm)")


if __name__ == "__main__":
    raise SystemExit(main())
