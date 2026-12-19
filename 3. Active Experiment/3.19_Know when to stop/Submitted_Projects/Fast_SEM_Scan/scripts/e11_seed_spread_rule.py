"""E11: a fixed seed-spread threshold, tested on the other-microscope images (post hoc exploration).

Choices fixed before this was run: logs/e11_choices_before_run.md.

Rule: with three trainings of the same model (seeds 0, 1, 2), the estimate of an image is the mean
of the three fractions, and it is accepted if the standard deviation of the three fractions is at
most 1.0 pp (one fifth of the 5 pp tolerance). Nothing is fitted.

Reads results/other_sem/roi_results.csv (one row per image and seed) and, for the description of
the main data, results/e8_ensemble/e3/heldout.csv. Runs no model.

    python scripts/e11_seed_spread_rule.py              # writes results/e11_seed_spread_rule/
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import statistics
from collections import defaultdict
from pathlib import Path

TOLERANCE_PP = 5.0
THRESHOLD_PP = 1.0
SEEDS = (0, 1, 2)
OTHER = Path("results/other_sem/roi_results.csv")
MAIN = Path("results/e8_ensemble/e3/heldout.csv")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def counts(images):
    """accepted within / accepted outside / not accepted within / not accepted outside."""
    c = {"n": len(images), "acc_within": 0, "acc_outside": 0, "rej_within": 0, "rej_outside": 0}
    for im in images:
        key = ("acc" if im["accepted"] else "rej") + ("_within" if im["error_pp"] <= TOLERANCE_PP else "_outside")
        c[key] += 1
    acc = [im["error_pp"] for im in images if im["accepted"]]
    c["mean_error_all_pp"] = statistics.fmean(im["error_pp"] for im in images) if images else float("nan")
    c["mean_error_accepted_pp"] = statistics.fmean(acc) if acc else float("nan")
    return c


def row(label, c):
    outside = c["acc_outside"] + c["rej_outside"]
    return (f"| {label} | {c['n']} | {outside} | {c['acc_within']} | {c['acc_outside']} | {c['rej_within']} | "
            f"{c['rej_outside']} | {(c['acc_within'] + c['acc_outside']) / c['n']:.2f} | "
            f"{c['mean_error_all_pp']:.2f} | {c['mean_error_accepted_pp']:.2f} |")


HEAD = ["| Group | Images | Outside 5 pp | Accepted, within | Accepted, outside (wrong accept) | "
        "Not accepted, within | Not accepted, outside | Share accepted | Mean error, all (pp) | "
        "Mean error, accepted (pp) |", "|---|---|---|---|---|---|---|---|---|---|"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/e11_seed_spread_rule")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    by_file = defaultdict(dict)
    for r in read_csv(OTHER):
        by_file[r["file_id"]][int(r["seed"])] = r
    images = []
    for file_id, per_seed in by_file.items():
        if sorted(per_seed) != list(SEEDS):
            raise SystemExit(f"file {file_id}: seeds {sorted(per_seed)}, expected {list(SEEDS)}")
        first = per_seed[0]
        refs = {float(per_seed[s]["reference_fraction"]) for s in SEEDS}
        if len(refs) != 1:
            raise SystemExit(f"file {file_id}: the seeds disagree on the reference fraction")
        fr = [float(per_seed[s]["predicted_fraction"]) for s in SEEDS]
        estimate = statistics.fmean(fr)
        spread_pp = 100 * statistics.pstdev(fr)
        signed = 100 * (estimate - refs.pop())
        images.append({
            "file_id": file_id, "sem": first["sem"], "detector": first["detector"], "dwell_cat": first["dwell_cat"],
            "specimen": first["specimen"], "roi": first["roi"],
            "fraction_seed0": fr[0], "fraction_seed1": fr[1], "fraction_seed2": fr[2],
            "estimate": estimate, "seed_spread_pp": spread_pp, "signed_error_pp": signed,
            "error_pp": abs(signed), "accepted": spread_pp <= THRESHOLD_PP,
        })
    images.sort(key=lambda im: (im["sem"], im["detector"], im["dwell_cat"], im["roi"]))
    fields = list(images[0])
    with open(out / "other_sem_images.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(images)

    main_rows = []
    for r in read_csv(MAIN):
        if r["state"] in ("bse_low", "bse_low+bse_high"):
            spread_pp = 100 * float(r["seed_frac_spread"])
            main_rows.append({"state": r["state"], "roi": r["roi"], "seed_spread_pp": spread_pp,
                              "signed_error_pp": float(r["signed_error_pp"]), "error_pp": float(r["error_pp"]),
                              "accepted": spread_pp <= THRESHOLD_PP})
    with open(out / "main_fields.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(main_rows[0]))
        w.writeheader()
        w.writerows(main_rows)

    md = ["# E11: fixed seed-spread threshold (post hoc exploration)", "",
          f"Rule: the estimate is the mean of the fractions from three trainings (seeds 0, 1, 2); accept if their "
          f"standard deviation is at most {THRESHOLD_PP:.1f} pp. Nothing is fitted. Choices fixed before the "
          "computation: `logs/e11_choices_before_run.md`. The other-microscope images show the same 12 fields "
          "with the same labels on three other SEMs (extension P2), so this tests a new instrument, not a new "
          "specimen.", "",
          "## Other-microscope images (the test)", "", *HEAD,
          row("all images", counts(images)),
          row("fast BSE, all instruments", counts([im for im in images
                                                   if im["detector"] == "BSE" and im["dwell_cat"] == "low"]))]
    groups = defaultdict(list)
    for im in images:
        groups[(im["sem"], im["detector"], im["dwell_cat"])].append(im)
    for (sem, det, dwell), ims in sorted(groups.items()):
        md.append(row(f"{sem}, {det}, {'fast' if dwell == 'low' else 'slow'}", counts(ims)))
    wrong = sorted((im for im in images if im["accepted"] and im["error_pp"] > TOLERANCE_PP),
                   key=lambda im: -im["error_pp"])
    md += ["", f"Wrong accepts: {len(wrong)}. The ten largest:"]
    md += [f"- file {im['file_id']}, {im['sem']}, {im['detector']}, {'fast' if im['dwell_cat'] == 'low' else 'slow'}, "
           f"{im['roi']}: {im['signed_error_pp']:+.2f} pp, seed spread {im['seed_spread_pp']:.2f} pp"
           for im in wrong[:10]] or ["- none"]
    md += ["", "## Main data, three-seed ensemble (description only: the threshold was chosen after these were seen)",
           "", *HEAD]
    for state in ("bse_low", "bse_low+bse_high"):
        md.append(row(state, counts([r for r in main_rows if r["state"] == state])))
    md += ["", "Here the estimate is the fraction of the averaged probability map (E8), not the mean of fractions.",
           "", "---",
           f"Inputs (sha256): {OTHER} {hashlib.sha256(OTHER.read_bytes()).hexdigest()}; "
           f"{MAIN} {hashlib.sha256(MAIN.read_bytes()).hexdigest()}.",
           f"Written {dt.datetime.now().astimezone().isoformat(timespec='seconds')} by "
           "scripts/e11_seed_spread_rule.py."]
    (out / "table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[4:-3]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
