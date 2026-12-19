"""Audit a material-specific atomic-column occupancy rule on Sm-BFO."""

import argparse
import json
from pathlib import Path

import numpy as np

from .confidence_blind import NEW_BFO, views_bfo
from .confidence_transfer import bounded_score
from .failure_audit import CANDIDATES
from .metrics import localization_metrics, pooled
from .run import write_csv
from .smbfo_transfer import BORDER, CROP_SIZE, central
from .wei_confidence import FEATURE_NAMES, error_at_threshold, frame_features


def occupancy(points, pixel_nm, lattice_nm):
    """Fraction of expected projected Bi/Sm and Fe columns detected."""
    if not np.isfinite(pixel_nm) or pixel_nm <= 0 or not np.isfinite(lattice_nm) or lattice_nm <= 0:
        raise ValueError("Physical pixel and lattice sizes must be positive and finite.")
    side_nm = (CROP_SIZE - 2 * BORDER) * pixel_nm
    expected = 2 * (side_nm / lattice_nm) ** 2
    return len(central(points)) / expected


def acceptance_score(fraction, upper):
    """Score density deficits, with gross excess routed to review."""
    return fraction if fraction <= upper else 0.


def logit_contributions(features, artifact):
    bounded = artifact["model"]
    selected = np.asarray(features)[bounded["indices"]]
    normalized = np.clip((selected - bounded["mean"]) / bounded["scale"],
                         -artifact["clip"], artifact["clip"])
    model = bounded["model"]
    terms = (normalized - model["mean"]) / model["scale"] * model["beta"][1:]
    return {f"logit_{FEATURE_NAMES[index]}": float(term)
            for index, term in zip(bounded["indices"], terms)}


def run(views, policy, previous, out):
    if list(CANDIDATES["previous"]) != policy["detector"] or policy["detector"] != previous["detector"]:
        raise ValueError("Frozen detector configuration differs from the evaluator.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for identity, field, image, truth, pixel_nm in views:
        xy, features = frame_features(image, pixel_nm)
        points = central(xy)
        fraction = occupancy(xy, pixel_nm, policy["lattice_nm"])
        rows.append({
            "image_id": identity, "group_id": field, "pixel_size_nm": pixel_nm,
            "predicted_columns": len(points), "reference_columns": len(truth),
            "occupancy": fraction, "score": acceptance_score(fraction, policy["maximum_occupancy"]),
            "v3_score": bounded_score(features, previous["model"], previous["clip"]) if len(points) else 0.,
            **localization_metrics(points, truth, pixel_size_nm=pixel_nm),
            **logit_contributions(features, previous),
        })
    summaries = []
    for field in ("all", *sorted({row["group_id"] for row in rows})):
        crop_rows = rows if field == "all" else [row for row in rows if row["group_id"] == field]
        for name, score_key, cutoff in (
            ("v4", "score", policy["minimum_occupancy"]),
            ("v3", "v3_score", previous["comparison_threshold"]),
        ):
            scored = [{**row, "score": row[score_key]} for row in crop_rows]
            summaries.append({
                "policy": name, "group_id": field,
                **error_at_threshold(scored, cutoff),
                "successful_rejected": sum(row["f1"] >= .8 and row["score"] < cutoff for row in scored),
                "failed_rejected": sum(row["f1"] < .8 and row["score"] < cutoff for row in scored),
                "pooled_f1": pooled(scored)["f1"],
            })
    write_csv(out / "frames.csv", rows)
    write_csv(out / "threshold.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--policy", default="results/confidence-v4-smbfo.json")
    parser.add_argument("--previous", default="results/confidence-v3.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    policy = json.loads(Path(args.policy).read_text())
    previous = json.loads(Path(args.previous).read_text())
    fields = NEW_BFO if args.development else policy["external_fields"]
    run(views_bfo(args.source_dir, fields), policy, previous, args.out)


if __name__ == "__main__":
    main()
