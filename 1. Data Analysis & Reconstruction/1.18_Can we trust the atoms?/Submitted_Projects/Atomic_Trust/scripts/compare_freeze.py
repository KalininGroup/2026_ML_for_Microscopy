"""Compare the development stage of two independent runs from their freeze.json files.

    python scripts/compare_freeze.py reports/final/freeze.json reports/reproducibility/modal_l4/freeze.json \
        --names "Kaggle, Tesla T4" "Modal, NVIDIA L4" --out reports/reproducibility/kaggle_vs_modal_development.md

The freeze holds everything decided on dev-calib scenes before any evaluation image is opened: the ranking
of all 18 enhancer + detector tracks, the main track, the tuned thresholds and the certified acceptance rule.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LEARNED = ("unet_sbd", "unet_n2v", "heat")


def _diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            yield from _diff(a.get(k), b.get(k), f"{path}/{k}")
    elif a != b:
        yield path, a, b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("freeze_a", type=Path)
    ap.add_argument("freeze_b", type=Path)
    ap.add_argument("--names", nargs=2, default=["run A", "run B"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    A, B = (json.loads(p.read_text()) for p in (a.freeze_a, a.freeze_b))
    na, nb = a.names
    ca, cb = A["choice"], B["choice"]
    rb = {(r["method"], r["detector"]): r for r in cb["ranking"]}
    rows, fixed_same, fixed_n, learned_max = [], 0, 0, 0.0
    for r in ca["ranking"]:
        k = (r["method"], r["detector"])
        s = rb[k]
        learned = r["method"] in LEARNED or r["detector"] in LEARNED
        d1, de = abs(r["f1"] - s["f1"]), abs(r["mean_error_px"] - s["mean_error_px"])
        if learned:
            learned_max = max(learned_max, d1)
        else:
            fixed_n += 1
            fixed_same += d1 == 0 and de == 0
        rows.append(f"| {k[0]} + {k[1]}{' (learned)' if learned else ''} | {r['f1']:.4f} | {s['f1']:.4f} | {d1:.4f} | "
                    f"{r['mean_error_px']:.4f} | {s['mean_error_px']:.4f} |")
    L = [f"# Development stage: {na} against {nb}", "",
         f"`{a.freeze_a}` against `{a.freeze_b}`. Same code, same data (checksums), different machines and GPUs.", "",
         "## Decisions frozen before evaluation", "",
         f"| | {na} | {nb} |", "|---|---|---|",
         f"| main track | {ca['method']} + {ca['detector']} | {cb['method']} + {cb['detector']} |",
         f"| dev-calib F1 of the main track | {ca['dev_calib_f1']:.4f} | {cb['dev_calib_f1']:.4f} |",
         f"| acceptance threshold | {ca['acceptance_threshold']} | {cb['acceptance_threshold']} |",
         f"| certified failure-rate target | {ca['acceptance_alpha']} | {cb['acceptance_alpha']} |",
         f"| tuned thresholds of detector v2 | {'identical' if A['tuned'].get('v2') == B['tuned'].get('v2') else 'differ'} | |",
         f"| tuned threshold of the heatmap U-Nets (learned) | {A['tuned'].get('heat_threshold')} | "
         f"{B['tuned'].get('heat_threshold')} |", "",
         "## Ranking of all tracks on dev-calib scenes", "",
         f"Tracks without a network trained in the run: **{fixed_same} of {fixed_n} identical** in F1 and mean "
         f"error. Learned tracks: largest F1 difference **{learned_max:.4f}**.", "",
         f"| Track | F1 {na} | F1 {nb} | F1 diff | error {na} (px) | error {nb} (px) |", "|---|---|---|---|---|---|",
         *rows, "",
         "## Every other difference in the freeze", "",
         "Model files and the fingerprint differ because the networks are retrained on a different GPU; all "
         "other differences are listed here.", ""]
    for p, x, y in _diff(A.get("static", {}), B.get("static", {}), "static"):
        L.append(f"* `{p}`: `{x}` / `{y}`")
    for p, x, y in _diff(A.get("tuned", {}), B.get("tuned", {}), "tuned"):
        L.append(f"* `{p}`: `{x}` / `{y}`")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
