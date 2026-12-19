"""B2/B3 experiment runner: evaluate specs under all outer protocols with caching.

Usage::

    python -m src.phase3b.experiments --stage sweep
    python -m src.phase3b.experiments --stage refine
    python -m src.phase3b.experiments --stage selection

Each evaluated spec stores fold-level OOF scores and summary metrics in
``results/phase3b/experiments/cache/``.  Stage tables are written to
``results/phase3b/experiments/<stage>_summary.csv``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase3b.config import RESULTS, load_config
from src.phase3b.estimators import Spec, build
from src.phase3b.feature_sets import feature_names, load_dev_dataset
from src.phase3b.validation import run_protocol, summarize

EXPERIMENTS = RESULTS / "experiments"
CACHE = EXPERIMENTS / "cache"
PROTOCOLS = ("repeated_stratified", "loso", "l2so")
TREE_MODELS = ("random_forest", "extra_trees", "gradient_boosting")


def evaluate(spec: Spec, protocol: str, repeats: int = 10, n_jobs: int = 6, estimator=None,
             label: str | None = None) -> dict:
    """Evaluate one spec under one protocol (cached)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    name = label or spec.name
    path = CACHE / f"{hashlib.sha1(f'{name}|{protocol}|{repeats}'.encode()).hexdigest()[:16]}.json"
    if path.exists():
        return json.loads(path.read_text())
    data = load_dev_dataset(spec.feature_set)
    estimator = estimator if estimator is not None else build(spec, data.feature_names)
    start = time.perf_counter()
    result = run_protocol(estimator, data, protocol, n_repeats=repeats, n_jobs=n_jobs)
    summary = summarize(result)
    record = {
        "name": name,
        **{k: v for k, v in spec.as_dict().items() if k != "name"},
        "protocol": protocol,
        "n_features": len(data.feature_names),
        "seconds": round(time.perf_counter() - start, 1),
        **summary,
        "aggregated": result.aggregated.to_dict(orient="list"),
        "fold_rows": pd.DataFrame(result.fold_rows).to_dict(orient="list"),
        "fold_info": result.fold_info,
    }
    path.write_text(json.dumps(record, default=_json_default))
    return record


def load_cached(name: str, protocol: str, repeats: int = 10) -> dict | None:
    """Return a cached evaluation record, or None if that run was not completed."""
    path = CACHE / f"{hashlib.sha1(f'{name}|{protocol}|{repeats}'.encode()).hexdigest()[:16]}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


SUMMARY_KEYS = [
    "agg_accuracy", "agg_macro_f1", "agg_contested_macro_f1", "agg_challenge_score",
    "agg_recall_sample", "agg_recall_instrument", "agg_recall_beam",
    "agg_precision_sample", "agg_precision_instrument", "agg_precision_beam",
    "agg_f1_sample", "agg_f1_instrument", "agg_f1_beam", "agg_confusion_matrix",
    "rep_mean_accuracy", "rep_sd_accuracy", "rep_mean_macro_f1", "rep_sd_macro_f1",
    "rep_mean_challenge_score", "rep_sd_challenge_score", "rep_min_challenge_score", "rep_max_challenge_score",
    "rep_mean_recall_instrument",
]


def flatten(record: dict) -> dict:
    row = {k: record.get(k) for k in ("name", "model", "feature_set", "specimen_mode", "scaler", "select_k",
                                      "hierarchical", "offsets", "protocol", "n_features", "seconds")}
    for key in SUMMARY_KEYS:
        if key in record:
            value = record[key]
            row[key] = json.dumps(value) if isinstance(value, list) else value
    return row


def run_specs(specs: list[Spec], stage: str, protocols=PROTOCOLS, repeats: int = 10, n_jobs: int = 6) -> pd.DataFrame:
    rows = []
    for i, spec in enumerate(specs, 1):
        for protocol in protocols:
            record = evaluate(spec, protocol, repeats, n_jobs)
            rows.append(flatten(record))
            print(f"[{stage} {i}/{len(specs)}] {protocol:20s} {spec.name:70s} "
                  f"acc={record['agg_accuracy']:.3f} mF1={record['agg_macro_f1']:.1f} "
                  f"score={record['agg_challenge_score']:.1f} "
                  f"rec(s/i/b)={record['agg_recall_sample']:.1f}/{record['agg_recall_instrument']:.1f}/"
                  f"{record['agg_recall_beam']:.1f} ({record['seconds']}s)", flush=True)
    table = pd.DataFrame(rows)
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(EXPERIMENTS / f"{stage}_summary.csv", index=False)
    return table


# --------------------------------------------------------------------------- stages
def sweep_specs(cfg: dict) -> list[Spec]:
    """B2 broad comparison: every model x feature set x specimen mode (standard scaling)."""
    specs = []
    for fs in cfg["feature_sets"]:
        for model in cfg["models"]:
            # Tree ensembles perform their own feature subsampling; univariate pre-selection is
            # only tuned for the linear / distance / Gaussian models (keeps the sweep tractable).
            k = ("all",) if model in TREE_MODELS else tuple(cfg["select_k"])
            for mode in cfg["specimen_modes"]:
                specs.append(Spec(model, fs, mode, "standard", k))
    return specs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["sweep", "refine", "selection"])
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    repeats = cfg["validation"]["repeated_stratified_repeats"]
    if args.stage == "sweep":
        run_specs(sweep_specs(cfg), "sweep", repeats=repeats, n_jobs=cfg["n_jobs"])
    elif args.stage == "refine":
        from src.phase3b.refine import refine_specs
        run_specs(refine_specs(cfg), "refine", repeats=repeats, n_jobs=cfg["n_jobs"])
    else:
        from src.phase3b.selection import run_selection
        run_selection(cfg)


if __name__ == "__main__":
    main()
