"""Develop bounded confidence on Wei and development Sm-BFO acquisitions."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import read_manifest, read_sample
from .failure_audit import CANDIDATES
from .metrics import localization_metrics
from .run import write_csv
from .smbfo_transfer import central
from .wei_confidence import error_at_threshold, fit, frame_features, score, select_threshold
from .wei_grouped import family
from .wei_transfer import check_wei_metadata

FEATURE_SETS = {
    "bounded_all": tuple(range(9)),
    "omit_strict": tuple(range(8)),
    "omit_strict_and_density": (0, 1, 2, 4, 5, 6, 7),
    "agreement_and_noise": (1, 2, 4, 5, 6, 7),
}
CLIP = 1.5


def features_for(values, indices):
    return np.asarray(values)[list(indices)]


def bounded_fit(rows, indices):
    # Fit the normalizer without held-out data, then limit extreme training
    # and deployment feature values symmetrically.
    selected = [{**r, "features": features_for(r["features"], indices)} for r in rows]
    preliminary = fit(selected)
    mean = np.asarray(preliminary["mean"])
    scale = np.asarray(preliminary["scale"])
    normalized = [
        {**r, "features": np.clip((r["features"] - mean) / scale, -CLIP, CLIP)}
        for r in selected
    ]
    return {"indices": list(indices), "mean": mean.tolist(), "scale": scale.tolist(), "model": fit(normalized)}


def bounded_score(values, model, clip=CLIP):
    selected = features_for(values, model["indices"])
    normalized = (selected - model["mean"]) / model["scale"]
    return score(np.clip(normalized, -clip, clip), model["model"])


def prepare_rows(dataset, *, smbfo=False):
    materials = {} if smbfo else check_wei_metadata(dataset)["records"]
    rows = []
    for row in read_manifest(dataset, "test"):
        image, truth = read_sample(dataset, row)
        nm = float(row["pixel_size_nm"])
        xy, features = frame_features(image, nm)
        if smbfo:
            truth, xy = central(truth), central(xy)
        rows.append({
            "image_id": row["image_id"], "group_id": row["group_id"],
            "family": family(materials.get(row["image_id"], {}).get("material", row["group_id"])),
            "features": features, "has_predictions": bool(len(xy)),
            **localization_metrics(xy, truth, pixel_size_nm=nm),
        })
    return rows


def scored(rows, model):
    return [
        {key: value for key, value in row.items() if key != "features"}
        | {"score": bounded_score(row["features"], model) if row["has_predictions"] else 0.}
        for row in rows
    ]


def held_out(rows, indices, anchors=()):
    results = []
    for material in sorted({r["family"] for r in rows}):
        test = [r for r in rows if r["family"] == material]
        groups = {r["group_id"] for r in test}
        development = [r for r in rows if r["group_id"] not in groups]
        results.extend(scored(test, bounded_fit([*development, *anchors], indices)))
    return results


def develop(wei, smbfo, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    training = prepare_rows(wei)
    development = prepare_rows(smbfo, smbfo=True)
    anchors = [{**row, "group_weight": 0.5} for row in development]
    previous = json.loads(Path("results/wei-confidence-v2.json").read_text())
    inherited = previous["threshold"]
    options, candidates = {}, []
    for name, indices in FEATURE_SETS.items():
        validation = held_out(training, indices, anchors)
        threshold = select_threshold(validation)
        model = bounded_fit([*training, *anchors], indices)
        # Test each Sm-BFO field with the other field as a positive anchor.
        sm_rows = []
        for group in sorted({row["group_id"] for row in anchors}):
            held_back = [row for row in anchors if row["group_id"] == group]
            remaining = [row for row in anchors if row["group_id"] != group]
            sm_rows.extend(scored(held_back, bounded_fit([*training, *remaining], indices)))
        cutoff = threshold if threshold is not None else inherited
        sm = error_at_threshold(sm_rows, cutoff)
        w = error_at_threshold(validation, cutoff)
        settings = {"model": model, "threshold": threshold, "feature_set": name, "clip": CLIP,
                    "comparison_threshold": cutoff, "detector": CANDIDATES["previous"],
                    "previous": {"threshold": inherited, "model": previous["model"]}}
        options[name] = settings
        candidates.append({
            "feature_set": name, "wei_qualified_threshold": threshold, "tested_threshold": cutoff,
            "wei_accepted": w["accepted"], "wei_failed": w["failed_accepted"],
            "smbfo_accepted": sm["accepted"], "smbfo_failed": sm["failed_accepted"],
        })
        write_csv(out / f"{name}-wei.csv", validation)
        write_csv(out / f"{name}-smbfo.csv", sm_rows)
    # Prefer candidates that satisfy the Wei budget. Otherwise the inherited
    # cutoff provides a Sm-BFO experiment only. Wei keeps its original model.
    selected = max(candidates, key=lambda row: (
        row["wei_qualified_threshold"] is not None, row["smbfo_accepted"] - row["smbfo_failed"], -row["wei_failed"], row["wei_accepted"]
    ))
    artifact = options[selected["feature_set"]]
    (out / "frozen.json").write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
    write_csv(out / "development.csv", candidates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wei", required=True)
    parser.add_argument("--smbfo", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    develop(args.wei, args.smbfo, args.out)
