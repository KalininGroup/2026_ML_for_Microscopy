"""Results table and figures for all tracks (T12; R11 to R15).

    export MH3_DATA=... MH3_RESULTS=...
    python scripts/make_results.py             # after scripts/final_test.py
    python scripts/make_results.py --dry-val   # after final_test.py --dry-val: dryrun_val_* files only

Reads <results>/final_test_<track>.json (scores of the final model) and
<results>/logbook/<track>.jsonl (effort: tries, GPU time, LLM usage) and writes

    <results>/results.md            the comparison table
    figures/cost_quality.png        martensite IoU against LLM cost and against GPU time
    figures/error_maps.png          SEM image, ground truth, and each track's prediction and error map

The fields in the error-map figure are picked by rule, not by eye: the worst, the
median and the best field of the first track (B0) by martensite IoU.
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from mh3._deps import error_map, load_pair, read_rows  # noqa: E402
from mh3.predict import colourise  # noqa: E402

TRACKS = ("B0", "B2", "B3")
SCORES = [  # (key in the score dict, label, format)
    ("iou_ferrite", "IoU ferrite", ".4f"),
    ("iou_martensite", "IoU martensite", ".4f"),
    ("miou", "mIoU", ".4f"),
    ("precision_ferrite", "precision ferrite", ".4f"),
    ("recall_ferrite", "recall ferrite", ".4f"),
    ("precision_martensite", "precision martensite", ".4f"),
    ("recall_martensite", "recall martensite", ".4f"),
    ("frac_err_pp", "martensite fraction error, signed (pp)", "+.2f"),
    ("frac_err_pp_ferrite", "ferrite fraction error, signed (pp)", "+.2f"),
    ("frac_mae_pp", "phase fraction error, mean absolute (pp)", ".2f"),
]
EFFORT = [
    ("tries", "tries", "d"), ("kept", "kept tries", "d"), ("gpu_min", "GPU minutes", ".1f"),
    ("llm_calls", "LLM calls", "d"), ("tokens_in", "tokens in", "d"), ("tokens_out", "tokens out", "d"),
    ("usd", "LLM cost (USD)", ".2f"),
]


def effort(track, results):
    """Totals over every logbook row of the track, failed and reverted tries included."""
    rows = read_rows(track, results)
    llm = [r["llm"] for r in rows if r.get("llm")]
    return {
        "tries": len(rows),
        "kept": sum(r.get("decision") == "keep" for r in rows),
        "gpu_min": sum(r.get("gpu_seconds") or 0 for r in rows) / 60,
        "llm_calls": sum(u.get("calls", 0) for u in llm),
        "tokens_in": sum(u.get("tokens_in", 0) for u in llm),
        "tokens_out": sum(u.get("tokens_out", 0) for u in llm),
        "usd": sum(u.get("cost_usd", 0) for u in llm),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-val", action="store_true", help="use the dryrun_val_* files of final_test.py --dry-val")
    ap.add_argument("--figures", default="figures", help="output folder for the figures")
    args = ap.parse_args(argv)
    results = os.environ.get("MH3_RESULTS", "results")
    prefix, out_prefix = ("dryrun_val", "dryrun_val_") if args.dry_val else ("final_test", "")
    banner = "DRY RUN on the validation images, not a test result" if args.dry_val else "Test images"

    final, cost = {}, {}
    for track in TRACKS:
        path = os.path.join(results, f"{prefix}_{track}.json")
        if not os.path.exists(path):
            print(f"{track}: no {path}, left out")
            continue
        with open(path) as fh:
            final[track] = json.load(fh)
        if final[track]["dry_run"] != args.dry_val:
            sys.exit(f"{path}: dry_run flag does not match the file name")
        cost[track] = effort(track, results)
    if not final:
        sys.exit(f"no {prefix}_<track>.json in {results}: run scripts/final_test.py first")
    tracks = list(final)

    n = {final[t]["scores"]["n_images"] for t in tracks}
    lines = [f"# Results: {banner} ({', '.join(map(str, sorted(n)))} images)", "",
             "| Measure | " + " | ".join(tracks) + " |", "|---|" + "---|" * len(tracks)]
    lines += [f"| {label} | " + " | ".join(format(final[t]["scores"][key], fmt) for t in tracks) + " |"
              for key, label, fmt in SCORES]
    lines.append("| validation IoU martensite of the same run | "
                 + " | ".join(f"{final[t]['val']['iou_martensite']:.4f}" for t in tracks) + " |")
    lines += [f"| {label} | " + " | ".join(format(cost[t][key], fmt) for t in tracks) + " |"
              for key, label, fmt in EFFORT]
    lines += ["", "Final model per track (chosen on validation only):", ""]
    lines += [f"- **{t}**: run `{final[t]['run_id']}`, {final[t]['selected_by']}. Config: `{json.dumps(final[t]['config'])}`"
              for t in tracks]
    lines += ["", "IoU, precision and recall are pooled over all pixels; ignored pixels (255) are left out. "
              "Fraction errors are per image, in percentage points; + means too much of that phase. "
              "Effort is summed over every try in the logbook, also failed and reverted ones; "
              "B0's tries are its seed runs."]
    table = os.path.join(results, f"{out_prefix}results.md")
    with open(table, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    os.makedirs(args.figures, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, key, label in ((axes[0], "usd", "LLM cost (USD)"), (axes[1], "gpu_min", "GPU minutes, all tries")):
        for t in tracks:
            x, y = cost[t][key], final[t]["scores"]["iou_martensite"]
            ax.scatter(x, y, s=60)
            ax.annotate(t, (x, y), textcoords="offset points", xytext=(6, 6))
        ax.set_xlabel(label)
        ax.margins(0.2)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("martensite IoU")
    fig.suptitle(f"Cost against quality. {banner}")
    fig.tight_layout()
    cost_fig = os.path.join(args.figures, f"{out_prefix}cost_quality.png")
    fig.savefig(cost_fig, dpi=200)
    plt.close(fig)

    per_image = sorted((p for p in final[tracks[0]]["scores"]["per_image"] if not np.isnan(p["iou_martensite"])),
                       key=lambda p: p["iou_martensite"])
    fields = list(dict.fromkeys(p["id"] for p in (per_image[0], per_image[len(per_image) // 2], per_image[-1])))
    cols = ["SEM image", "ground truth"] + [f"{t} {what}" for t in tracks for what in ("prediction", "errors")]
    fig, axes = plt.subplots(len(fields), len(cols), figsize=(2.2 * len(cols), 2.3 * len(fields) + 0.6), squeeze=False)
    for i, sid in enumerate(fields):
        image, gt = load_pair(sid)
        panels = [image, colourise(gt)]
        for t in tracks:
            pred = np.array(Image.open(os.path.join(results, f"{prefix}_pred", t, f"{sid}.png")))
            panels += [colourise(pred), error_map(image, pred, gt)]
        for j, panel in enumerate(panels):
            axes[i, j].imshow(panel, cmap="gray", vmin=0, vmax=255)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(cols[j], fontsize=9)
        axes[i, 0].set_ylabel(f"field {sid}", fontsize=9)
    fig.suptitle(f"{banner}. Errors: red = missed martensite, blue = false martensite, yellow = ignored. "
                 f"Fields: worst, median, best of {tracks[0]}", fontsize=9)
    fig.tight_layout()
    maps_fig = os.path.join(args.figures, f"{out_prefix}error_maps.png")
    fig.savefig(maps_fig, dpi=200)
    plt.close(fig)
    print(f"\nwrote {table}, {cost_fig}, {maps_fig}")


if __name__ == "__main__":
    main()
