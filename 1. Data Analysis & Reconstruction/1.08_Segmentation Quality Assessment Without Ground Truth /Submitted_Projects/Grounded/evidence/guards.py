"""What our experiments share: the split of the lamella images, checks that no held-back image or milling series gets into a training set, and the 95% range from redrawing whole series."""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import time
from typing import Iterable

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
SPLIT_PATH = REPO / "shared/splits/lamella_split.json"

LABELLED_VESICLE = frozenset({"CryoET008", "CryoET020", "CryoET024", "CryoET030", "CryoET042"})
LABELLED_PLACENTA = frozenset({"WL011", "WL019"})
LABELLED_3D = LABELLED_VESICLE | LABELLED_PLACENTA


def load_lamella_split() -> dict:
    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def lamella_holdout_ids() -> frozenset[str]:
    return frozenset(load_lamella_split()["holdout"])


def lamella_seq_map() -> dict[str, str]:
    sp = load_lamella_split()
    return {img_id: c["cluster_id"] for c in sp["clusters"] for img_id in c["ids"]}


def lamella_fold_map() -> dict[str, int]:
    sp = load_lamella_split()
    return {img_id: int(fn.split("_")[1]) for fn, ids in sp["dev_folds"].items() for img_id in ids}


def assert_no_holdout(image_ids: Iterable[str], context: str = "") -> None:
    leaked = sorted(set(image_ids) & lamella_holdout_ids())
    if leaked:
        raise RuntimeError(
            f"HARD GUARDRAIL VIOLATION ({context}): touched {len(leaked)} locked lamella holdout IDs: {leaked[:5]}"
        )


def assert_no_seq_leak(train_ids: Iterable[str], val_ids: Iterable[str], context: str = "") -> None:
    assert_no_holdout(train_ids, f"{context}:train")
    assert_no_holdout(val_ids, f"{context}:val")
    smap = lamella_seq_map()
    tr_seqs = {smap[i] for i in train_ids}
    va_seqs = {smap[i] for i in val_ids}
    overlap = sorted(tr_seqs & va_seqs)
    if overlap:
        raise RuntimeError(
            f"HARD GUARDRAIL VIOLATION ({context}): {len(overlap)} milling sequences leaked across train/val: {overlap[:5]}"
        )


def assert_no_labelled_3d(case_ids: Iterable[str], context: str = "") -> None:
    norm = {c.split("__")[0].replace("ves_", "").replace("pla_", "") for c in case_ids}
    leaked = sorted(norm & LABELLED_3D)
    if leaked:
        raise RuntimeError(
            f"HARD GUARDRAIL VIOLATION ({context}): labelled 3D volumes used in training/tuning: {leaked}"
        )


def assert_training_healthy(
    loss_start: float,
    loss_end: float,
    first_grad_norm: float,
    val_preds: np.ndarray,
    *,
    max_loss_ratio: float = 0.90,
    context: str = "",
) -> dict:
    checks = {
        "loss_start": float(loss_start),
        "loss_end": float(loss_end),
        "loss_ratio": float(loss_end / max(loss_start, 1e-9)),
        "first_grad_norm": float(first_grad_norm),
        "n_unique_pred_classes": int(len(np.unique(val_preds))),
    }
    if not np.isfinite(loss_start) or not np.isfinite(loss_end):
        raise RuntimeError(f"TRAINING SANITY FAIL ({context}): non-finite loss {checks}")
    if not np.isfinite(first_grad_norm) or first_grad_norm <= 0.0:
        raise RuntimeError(f"TRAINING SANITY FAIL ({context}): zero/NaN first-step gradient {checks}")
    if loss_end >= max_loss_ratio * loss_start:
        raise RuntimeError(
            f"TRAINING SANITY FAIL ({context}): loss did not decrease enough "
            f"({loss_start:.4f} -> {loss_end:.4f}, ratio={checks['loss_ratio']:.3f} >= {max_loss_ratio})"
        )
    if checks["n_unique_pred_classes"] < 2:
        raise RuntimeError(f"TRAINING SANITY FAIL ({context}): predictions collapsed to 1 class {checks}")
    checks["healthy"] = True
    return checks


def cluster_bootstrap_ci(
    per_cluster_vals: dict[str, float] | list[float],
    n_boot: int = 5000,
    seed: int = 20261216,
) -> dict[str, float]:
    arr = np.asarray(
        list(per_cluster_vals.values()) if isinstance(per_cluster_vals, dict) else per_cluster_vals,
        dtype=np.float64,
    )
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n_clusters": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
        "n_clusters": int(len(arr)),
    }


def file_sha256(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True).strip()
    except Exception:
        return "unknown"


def stamp_result(
    out_json: str | pathlib.Path,
    script_path: str | pathlib.Path,
    experiment_id: str,
    config: dict,
    metrics: dict,
    sanity: dict,
) -> dict:
    out_p = pathlib.Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "experiment_id": experiment_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": git_head(),
        "script_path": str(pathlib.Path(script_path).resolve().relative_to(REPO)),
        "script_sha256": file_sha256(script_path),
        "guards_sha256": file_sha256(__file__),
        "config": config,
        "sanity": sanity,
        "metrics": metrics,
    }
    tmp = out_p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    tmp.replace(out_p)
    return receipt
