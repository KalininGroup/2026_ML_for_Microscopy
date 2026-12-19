"""Per-scan outcomes of the combined detector, and what they say about slow and abrupt damage.

    .\\py.cmd scripts\\failure_analysis.py            # validation and training scans (about 10 min)
    .\\py.cmd scripts\\failure_analysis.py val        # validation scans only

Every scan is streamed through CombinedDetector line by line, as in scoring, with the fixed
official threshold. For each scan we keep the alarm line, which alarm raised it (spike check
or TipNet), the named type, and from the organizers' labels the onset, the first line where
the change is measurable (more than 0.3 nm) and, for blunting and fracture, the true apex
radius on the alarm line.
Writes results/failure_analysis.csv (one row per scan) and results/failure_analysis.md.
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.demo import stream
from tipdet.evaluation import true_radius
from tipdet.io import CLASS_NAMES, load_manifest

TAU = 0.5000168718397554          # as in scripts/make_submission.py
GRADUAL, ABRUPT = (1,), (2, 3, 4)
FIELDS = ["split", "scan_id", "class", "pixel_size_nm", "onset", "first_visible", "alarm", "delay",
          "delay_after_visible", "outcome", "fired_by", "named_type", "radius_at_alarm_nm", "radius_end_nm"]


def run(entry):
    label = entry["label"]
    alarm = fired_by = probs = None
    for step in stream(entry):
        if alarm is None and step["p_deg"] >= TAU:
            alarm = step["y"]
            fired_by = step["detector"].fired_by[0] if step["detector"].fired_by else None
        probs = step["class_probs"]
    cls, onset = label["degradation_class"], label["onset_line"]
    visible = label.get("first_observable_line", -1)
    if cls == 0:
        outcome = "clean" if alarm is None else "false alarm"
    elif alarm is None:
        outcome = "missed"
    else:
        outcome = "premature" if alarm < onset else "caught"
    caught = outcome == "caught"
    radius = true_radius(entry)
    return {"split": entry["split"], "scan_id": entry["scan_id"], "class": CLASS_NAMES[cls],
            "pixel_size_nm": entry["pixel_size_nm"], "onset": onset, "first_visible": visible,
            "alarm": -1 if alarm is None else alarm, "delay": alarm - onset if caught else "",
            "delay_after_visible": alarm - visible if caught and visible >= 0 else "",
            "outcome": outcome, "fired_by": fired_by or "",
            "named_type": "clean" if alarm is None else CLASS_NAMES[1 + int(np.argmax(probs[1:]))],
            "radius_at_alarm_nm": round(float(radius[alarm]), 2) if caught and radius is not None else "",
            "radius_end_nm": round(float(radius[-1]), 2) if radius is not None else ""}


def median(values):
    values = [v for v in values if v != ""]
    return "n/a" if not values else f"{np.median(values):g}"


def table(rows, title):
    out = [f"### {title}", "",
           "| Damage type | Scans | Caught | Raised by spike check / TipNet | Median delay after onset | "
           "Median delay after the change is measurable | Caught on the onset line or the next |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    groups = [(CLASS_NAMES[c].replace("_", " "), (c,)) for c in range(1, 5)]
    groups += [("**Gradual** (blunting)", GRADUAL), ("**Abrupt** (fracture, double tip, debris)", ABRUPT)]
    for name, classes in groups:
        mine = [r for r in rows if r["class"] in [CLASS_NAMES[c] for c in classes]]
        caught = [r for r in mine if r["outcome"] == "caught"]
        spike = sum(r["fired_by"] == "spike" for r in caught)
        out.append(f"| {name} | {len(mine)} | {len(caught)} | {spike} / {len(caught) - spike} | "
                   f"{median([r['delay'] for r in caught])} | {median([r['delay_after_visible'] for r in caught])} | "
                   f"{sum(r['delay'] <= 1 for r in caught)} |")
    return out + [""]


def main():
    splits = [a for a in sys.argv[1:] if a in ("val", "train")] or ["val", "train"]
    entries = [e for split in splits for e in load_manifest(split)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(run, entries))
    with open(paths.RESULTS / "failure_analysis.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    text = ["# Failure analysis", "",
            "Produced by `scripts/failure_analysis.py`. One row per scan: `results/failure_analysis.csv`.",
            f"Combined detector, streamed line by line, threshold tau = {TAU}. Delays are in scan lines. "
            "\"Measurable\" is the organizers' label `first_observable_line`: the first line where the damaged "
            "image differs from the healthy one by more than 0.3 nm.", ""]
    for split in splits:
        mine = [r for r in rows if r["split"] == split]
        text += table(mine, f"{'Validation' if split == 'val' else 'Training'} scans ({len(mine)})")
        blunt = [r for r in mine if r["class"] == "gradual_blunting"]
        text += [f"Gradual blunting, scan by scan ({split}):", "",
                 "| Scan | nm per pixel | Onset | Measurable from | Alarm | Delay | Delay after measurable | "
                 "True apex radius at the alarm, nm | Radius at the end of the scan, nm |",
                 "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in sorted(blunt, key=lambda r: (r["delay"] == "", r["delay"] if r["delay"] != "" else 0)):
            alarm = r["alarm"] if r["alarm"] >= 0 else r["outcome"]
            text.append(f"| {r['scan_id']} | {r['pixel_size_nm']:g} | {r['onset']} | {r['first_visible']} | {alarm} | "
                        f"{r['delay']} | {r['delay_after_visible']} | {r['radius_at_alarm_nm']} | {r['radius_end_nm']} |")
        text.append("")
        damaged = [r for r in mine if r["outcome"] == "caught"]
        gradual = {"gradual_blunting"}
        same = sum((r["class"] in gradual) == (r["named_type"] in gradual) for r in damaged)
        exact = sum(r["class"] == r["named_type"] for r in damaged)
        text += [f"Damage type on the {len(damaged)} caught scans ({split}): the exact type is right in {exact}; "
                 f"gradual versus abrupt is right in {same}.", ""]
    (paths.RESULTS / "failure_analysis.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
