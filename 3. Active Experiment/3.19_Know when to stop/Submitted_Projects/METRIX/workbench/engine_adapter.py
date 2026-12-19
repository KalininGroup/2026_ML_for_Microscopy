"""Thin adapter between the METRIX Workbench and the frozen METRIX v1 engine.

Scientific logic lives in ``src/reliable_sem`` (read-only).  This module only:

* locates frozen processed data and frozen result files (env-overridable, read-only);
* loads (or fits once, then caches) the three specimen-held-out fold models exactly as
  ``scripts/run_outer.py`` does: ``fit_final_v1`` on the two training specimens with a
  guarded label loader that raises on any outer-test ROI;
* sequences the frozen policy (:func:`reliable_sem.v1_final.decide_final`) step by step
  for one ROI, acquiring only the views the policy actually requests and reading only
  those views' pixels before the corresponding decision;
* returns JSON-serialisable observation-state payloads (no reference labels, no
  evaluation-only fields) plus PNG assets of acquired observations / masks.

Observation-state vs evaluation-only separation
------------------------------------------------
Nothing in this module reads a held-out ROI's reference label.  Training-fold labels are
used only inside ``fit_final_v1`` for the two *training* specimens of each fold.  Any
reference-fraction / reference-mask / error / counterfactual information is produced by
``workbench.evaluation`` through a separate retrospective endpoint.

Frozen policy (docs/v1-freeze.md; FinalConfig defaults):
1. always acquire ``bse_low`` then ``se_low`` (no acceptance gate before both exist);
2. Stage-1 fused fraction = mean(bse_low raw Otsu fraction, se_low raw + fold SE offset);
   D_low = 1 - IoU(bse_low mask, se_low mask); if D_low <= T (0.70) -> ACCEPT;
3. otherwise REQUEST ``bse_high``; Stage-2 fused = mean(bse_high raw, se_low calibrated);
   D_high = 1 - IoU(bse_high mask, se_low mask); if D_high <= T -> ACCEPT else ABSTAIN.
``se_high`` is not part of frozen v1 and is never acquired, shown or faked.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import pickle
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

WORKBENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = WORKBENCH_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from reliable_sem.core import Dataset, iou  # noqa: E402
from reliable_sem.v1 import BaseThresholdModel, NormalizedStore, view_cost  # noqa: E402
from reliable_sem.v1_final import (  # noqa: E402
    FinalConfig,
    FinalEvidence,
    FinalV1Model,
    config_dict,
    decide_final,
    fit_final_v1,
)

# --------------------------------------------------------------------------------------
# Constants / metadata (no scientific numbers are invented here; everything is read
# from the frozen engine, processed index, or frozen result files)
# --------------------------------------------------------------------------------------

POLICY_NAME = "METRIX_adaptive"
METHOD_NAME = "otsu"
RESULT_VERSION = "v1_outer (frozen 2026-12-16/17)"
WORKBENCH_VERSION = "1.0.0"


def _engine_package_version() -> str:
    try:
        import tomllib

        with (REPO_ROOT / "pyproject.toml").open("rb") as fh:
            return str(tomllib.load(fh).get("project", {}).get("version", "unknown"))
    except Exception:  # pragma: no cover - defensive
        return "unknown"


ENGINE_PACKAGE_VERSION = _engine_package_version()
ENGINE_VERSION_LABEL = (
    f"metrix-reliable-sem v{ENGINE_PACKAGE_VERSION} · frozen METRIX v1 "
    f"(policy {POLICY_NAME}, method {METHOD_NAME}, T = 0.70)"
)

DEFAULT_DATA_DIR = Path(r"G:\michack3-work\data\processed")
CACHE_PATH = WORKBENCH_DIR / ".cache" / "fold_models_v1.pkl"

# Views the frozen policy can ever request.  ``se_high`` exists in the processed index
# but is NOT part of frozen v1 and is deliberately excluded from every workbench path.
POLICY_VIEWS: tuple[str, ...] = ("bse_low", "se_low", "bse_high")
ALL_INDEX_VIEWS: tuple[str, ...] = ("bse_low", "bse_high", "se_low", "se_high")

VIEW_META: dict[str, dict[str, Any]] = {
    "bse_low": {
        "view_label": "BSE-low",
        "detector": "BSE",
        "in_frozen_v1": True,
        "role": "stage1_mandatory_first",
        "role_text": "Stage 1 mandatory: always acquired first (low dwell).",
    },
    "se_low": {
        "view_label": "SE-low",
        "detector": "SE",
        "in_frozen_v1": True,
        "role": "stage1_mandatory_second",
        "role_text": "Stage 1 mandatory: always requested before the first acceptance gate (low dwell).",
    },
    "bse_high": {
        "view_label": "BSE-high",
        "detector": "BSE",
        "in_frozen_v1": True,
        "role": "stage2_escalation_only",
        "role_text": "Stage 2 escalation only: requested if D_low > T (high dwell).",
    },
    "se_high": {
        "view_label": "SE-high",
        "detector": "SE",
        "in_frozen_v1": False,
        "role": "not_implemented",
        "role_text": "NOT part of frozen METRIX v1 — unavailable (not implemented); never requested.",
    },
}

COST_UNITS = (
    "cost proxy units = dwell_s * 1e6 * pixel_count summed over distinct requested views "
    "(1024x1024 crop = 1,048,576 px). Proxy only: not measured acquisition time or electron dose."
)
COST_FORMULA = "dwell_s * 1e6 * pixel_count per distinct requested view; cumulative per ROI"
COST_NOTE = "Dwell-based proxy only — not real acquisition time and not electron dose."

MASK_SOURCE_TEXT = {
    "bse_low": "Otsu threshold on percentile-normalized BSE-low (engine base.predict_mask, polarity fitted on training folds only)",
    "se_low": "Otsu threshold on percentile-normalized SE-low (engine base.predict_mask, polarity fitted on training folds only)",
    "bse_high": "Otsu threshold on percentile-normalized BSE-high (engine base.predict_mask, polarity fitted on training folds only)",
}

NO_PHYSICAL_SCALE_NOTE = (
    "Registered 1024 x 1024 px processed crop. No verified physical scale is available in this "
    "pipeline, so no physical scale bar is shown (pixel dimensions only)."
)

DISAGREEMENT_DEFINITION = (
    "D = 1 - IoU(mask_A, mask_B): cross-detector binary mask disagreement between the Otsu "
    "carbide masks of two detectors on the same registered ROI. It is NOT an error estimate, "
    "NOT a confidence probability and NOT an uncertainty interval."
)


class DataUnavailable(RuntimeError):
    """Processed data or the frozen engine cannot be loaded."""


class UnknownROI(KeyError):
    pass


class PolicyViolation(RuntimeError):
    """A replay/observation request that the frozen policy does not permit."""


# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EnginePaths:
    data_dir: Path
    results_dir: Path
    repo_root: Path = REPO_ROOT


def resolve_paths(data_dir: str | os.PathLike | None = None, results_dir: str | os.PathLike | None = None) -> EnginePaths:
    """Resolve read-only data/results directories (env-overridable)."""
    dd = data_dir or os.environ.get("METRIX_DATA_DIR") or DEFAULT_DATA_DIR
    rd = results_dir or os.environ.get("METRIX_RESULTS_DIR") or (REPO_ROOT / "results")
    return EnginePaths(Path(dd), Path(rd), REPO_ROOT)


# --------------------------------------------------------------------------------------
# Replay session state (server-side, per browser session id)
# --------------------------------------------------------------------------------------


@dataclass
class ReplaySession:
    sid: str
    roi: str
    created_at: float
    epoch: int = 1
    state: str = "ready"  # ready -> awaiting_se_low -> awaiting_bse_high -> decided
    acquired: list[str] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    step_index: int = 0
    cumulative_cost: float = 0.0
    decision_kind: str | None = None  # REQUEST | ACCEPT | ABSTAIN
    final_decision: dict[str, Any] | None = None  # engine dict, server-side only
    stage1: dict[str, Any] | None = None  # engine evidence facts needed for public state
    stage2: dict[str, Any] | None = None
    displayed_mask_view: str | None = None
    last_was_noop: bool = False


# --------------------------------------------------------------------------------------
# Observation engine
# --------------------------------------------------------------------------------------


class ObservationEngine:
    """Frozen-v1 replay engine for observation state only (never touches reference labels)."""

    def __init__(
        self,
        paths: EnginePaths | None = None,
        *,
        dataset: Any | None = None,
        use_cache: bool = True,
        verify: bool = True,
        verify_rows: bool = True,
        tolerance_pp: float = 5.0,
    ) -> None:
        self.paths = paths or resolve_paths()
        self.use_cache = use_cache
        self.verify_rows = bool(verify_rows)
        self.tolerance_pp = float(tolerance_pp)
        self.config = FinalConfig()  # frozen defaults: otsu, se_offset, T=0.70, escalate, abstain
        self.lock = threading.RLock()
        self._folds: dict[str, dict[str, Any]] = {}
        self._sessions: dict[str, ReplaySession] = {}
        self._mask_cache: dict[tuple[str, str], np.ndarray] = {}
        self._png_cache: dict[tuple[str, str], bytes] = {}
        self.cache_status: dict[str, Any] = {"loaded": False, "saved": False, "path": str(CACHE_PATH)}
        self.verification: dict[str, Any] = {"checked": 0, "matched": 0, "mismatches": [], "available": False}
        self.warmed = False
        self.load_error: str | None = None

        if not self.paths.data_dir.exists():
            raise DataUnavailable(
                f"Processed data directory not found: {self.paths.data_dir}. "
                "Set METRIX_DATA_DIR to the processed starter data directory (index.json, images/, labels/)."
            )
        if not (self.paths.data_dir / "index.json").exists():
            raise DataUnavailable(f"index.json not found in {self.paths.data_dir}")
        try:
            self.dataset = dataset if dataset is not None else Dataset(self.paths.data_dir)
        except Exception as exc:  # pragma: no cover - defensive
            raise DataUnavailable(f"Could not load processed dataset: {exc}") from exc
        self.regions: list[dict[str, Any]] = list(self.dataset.regions)
        self._region_by_roi: dict[str, dict[str, Any]] = {r["roi"]: r for r in self.regions}
        self.store = NormalizedStore(self.dataset)
        if verify:
            try:
                self.warmup()
            except DataUnavailable:
                raise
            except Exception as exc:  # keep the app alive with an explicit error state
                self.load_error = f"{type(exc).__name__}: {exc}"

    # ------------------------------------------------------------------ models / cache

    def _data_fingerprint(self) -> str:
        """Fingerprint of processed index, npy file stats and frozen engine sources."""
        h = hashlib.sha256()
        h.update(b"metrix-workbench-fold-cache-v1\n")
        d = self.paths.data_dir
        candidates: list[Path] = [d / "index.json"]
        for sub in ("images", "labels"):
            folder = d / sub
            if folder.exists():
                candidates.extend(sorted(folder.glob("*.npy")))
        for path in candidates:
            try:
                st = path.stat()
                rel = path.relative_to(d).as_posix()
                h.update(f"{rel}|{st.st_size}|{st.st_mtime_ns}\n".encode())
            except OSError:
                h.update(f"{path.name}|missing\n".encode())
        engine_dir = Path(sys.modules["reliable_sem"].__file__).resolve().parent
        for name in ("v1_final.py", "v1.py", "core.py"):
            h.update(name.encode())
            try:
                h.update((engine_dir / name).read_bytes())
            except OSError:
                h.update(b"<missing>")
        return h.hexdigest()

    def _rebuild_model(self, record: dict[str, Any]) -> FinalV1Model:
        cfg = FinalConfig(**record["config"])
        base = BaseThresholdModel({k: (v[0], bool(v[1])) for k, v in record["base_parameters"].items()})
        return FinalV1Model(cfg, base, float(record["se_offset"]), record["training_specimens"])

    def _read_cache(self, fingerprint: str) -> dict[str, Any] | None:
        if not self.use_cache or not CACHE_PATH.exists():
            return None
        try:
            with CACHE_PATH.open("rb") as fh:
                payload = pickle.load(fh)
        except Exception:
            return None
        if not isinstance(payload, dict) or payload.get("fingerprint") != fingerprint:
            return None
        if payload.get("workbench_cache_schema") != 1:
            return None
        return payload

    def _write_cache(self, fingerprint: str, folds: dict[str, dict[str, Any]]) -> None:
        if not self.use_cache:
            return
        try:
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "workbench_cache_schema": 1,
                "fingerprint": fingerprint,
                "created_at": time.time(),
                "note": "Fitted parameters of the frozen METRIX v1 fold models; rebuilt only via fit_final_v1.",
                "folds": folds,
            }
            tmp = CACHE_PATH.with_suffix(".tmp")
            with tmp.open("wb") as fh:
                pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(CACHE_PATH)
            self.cache_status["saved"] = True
        except Exception as exc:  # caching is an optimisation; never fail hard on it
            self.cache_status["error"] = f"{type(exc).__name__}: {exc}"

    def _guarded_label(self, allowed_rois: set[str]):
        real = self.dataset.label

        def loader(roi: str):
            if roi not in allowed_rois:
                raise AssertionError(f"Outer-test label access attempted: {roi}")
            return real(roi)

        return loader

    def _fit_all_folds(self) -> dict[str, dict[str, Any]]:
        fitted: dict[str, dict[str, Any]] = {}
        for held_out, outer_train, outer_test in self.dataset.folds():
            allowed = {r["roi"] for r in outer_train}
            model = fit_final_v1(outer_train, self.store, self._guarded_label(allowed), self.config)
            if held_out in model.training_specimens:  # pragma: no cover - engine invariant
                raise RuntimeError(f"Fold leak: held-out specimen {held_out} in training set")
            fitted[held_out] = {
                "held_out": held_out,
                "training_specimens": sorted(model.training_specimens),
                "training_rois": len(outer_train),
                "test_rois": len(outer_test),
                "se_offset": float(model.se_offset),
                "base_parameters": {v: [p[0], bool(p[1])] for v, p in model.base.parameters.items()},
                "config": config_dict(model.config),
                "model": model,
            }
        return fitted

    def warmup(self, force_refit: bool = False) -> None:
        """Load cached fold models or fit them with the frozen engine, then verify rows."""
        with self.lock:
            if self.warmed and not force_refit:
                return
            fingerprint = self._data_fingerprint()
            folds: dict[str, dict[str, Any]] | None = None
            cached_used = False
            if not force_refit:
                payload = self._read_cache(fingerprint)
                if payload is not None:
                    try:
                        folds = {}
                        for name, rec in payload["folds"].items():
                            entry = dict(rec)
                            entry["model"] = self._rebuild_model(rec)
                            folds[name] = entry
                        cached_used = True
                    except Exception:
                        folds = None
            if folds is None:
                folds = self._fit_all_folds()
                self._write_cache(fingerprint, {k: {kk: vv for kk, vv in v.items() if kk != "model"} for k, v in folds.items()})
            self._folds = folds
            self.cache_status["loaded"] = cached_used
            self.cache_status["fingerprint"] = fingerprint[:16]
            self.warmed = True
            if self.verify_rows:
                self._verify_against_frozen_rows()

    def ensure_ready(self) -> None:
        if not self.warmed:
            self.warmup()

    # ------------------------------------------------------------------ frozen row check

    def _frozen_rows_path(self) -> Path:
        return self.paths.results_dir / "v1_outer" / "rows.csv"

    def _verify_against_frozen_rows(self) -> None:
        """Recompute every ROI with the engine and compare to frozen rows.csv (no labels)."""
        path = self._frozen_rows_path()
        report: dict[str, Any] = {
            "available": False,
            "source": str(path),
            "policy": POLICY_NAME,
            "checked": 0,
            "matched": 0,
            "mismatches": [],
            "fields": [
                "accepted", "reason", "requested", "cost_proxy", "prediction_fraction",
                "risk_at_stop_pp", "reliability_score", "stop_stage", "low_pred", "se_raw",
                "se_pred", "high_pred", "fused_low_se", "fused_high_se", "mask_iou_low_se",
                "mask_risk_low_se", "mask_iou_high_se", "mask_risk_high_se",
            ],
            "tolerance": "abs diff <= 1e-9 for fractions; 1e-6 for cost_proxy (floats recomputed in-memory)",
        }
        if not path.exists():
            report["note"] = "Frozen rows.csv not found; live replay was not cross-checked against it."
            self.verification = report
            return
        report["available"] = True
        with path.open(newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r["policy"] == POLICY_NAME]
        by_roi = {r["roi"]: r for r in rows}
        for region in self.regions:
            roi = region["roi"]
            row = by_roi.get(roi)
            if row is None:
                report["mismatches"].append({"roi": roi, "field": "<row>", "issue": "missing in rows.csv"})
                continue
            model = self._fold_model_for_roi(roi)
            evidence = model.evidence(region, self.store)
            decision = decide_final(evidence, model.config)
            report["checked"] += 1
            ok = True
            expected = {
                "accepted": row["accepted"] == "True",
                "reason": row["reason"],
                "requested": row["requested"],
                "cost_proxy": float(row["cost_proxy"]),
                "prediction_fraction": float(row["prediction_fraction"]),
                "risk_at_stop_pp": float(row["risk_at_stop_pp"]),
                "reliability_score": float(row["reliability_score"]),
                "stop_stage": row["stop_stage"],
                "low_pred": float(row["low_pred"]),
                "se_raw": float(row["se_raw"]),
                "se_pred": float(row["se_pred"]),
                "high_pred": float(row["high_pred"]),
                "fused_low_se": float(row["fused_low_se"]),
                "fused_high_se": float(row["fused_high_se"]),
                "mask_iou_low_se": float(row["mask_iou_low_se"]),
                "mask_risk_low_se": float(row["mask_risk_low_se"]),
                "mask_iou_high_se": float(row["mask_iou_high_se"]),
                "mask_risk_high_se": float(row["mask_risk_high_se"]),
            }
            actual = {
                "accepted": bool(decision["accepted"]),
                "reason": decision["reason"],
                "requested": decision["requested"],
                "cost_proxy": float(decision["cost_proxy"]),
                "prediction_fraction": float(decision["prediction_fraction"]),
                "risk_at_stop_pp": float(decision["risk_at_stop_pp"]),
                "reliability_score": float(decision["reliability_score"]),
                "stop_stage": decision["stop_stage"],
                "low_pred": float(evidence.low_pred),
                "se_raw": float(evidence.se_raw),
                "se_pred": float(evidence.se_pred),
                "high_pred": float(evidence.high_pred),
                "fused_low_se": float(evidence.fused_low_se),
                "fused_high_se": float(evidence.fused_high_se),
                "mask_iou_low_se": float(evidence.mask_iou_low_se),
                "mask_risk_low_se": float(evidence.mask_risk_low_se),
                "mask_iou_high_se": float(evidence.mask_iou_high_se),
                "mask_risk_high_se": float(evidence.mask_risk_high_se),
            }
            for key, exp in expected.items():
                act = actual[key]
                if isinstance(exp, (bool, str)):
                    same = act == exp
                else:
                    # cost_proxy is a sum of at most three view costs recomputed in memory.
                    same = abs(float(act) - float(exp)) <= (1e-6 if key == "cost_proxy" else 1e-9)
                if not same:
                    ok = False
                    report["mismatches"].append({"roi": roi, "field": key, "frozen": exp, "recomputed": act})
            if ok:
                report["matched"] += 1
        self.verification = report

    # ------------------------------------------------------------------ metadata

    def _fold_model_for_roi(self, roi: str) -> FinalV1Model:
        region = self._region(roi)
        return self._folds[region["specimen"]]["model"]

    def _region(self, roi: str) -> dict[str, Any]:
        try:
            return self._region_by_roi[roi]
        except KeyError as exc:
            raise UnknownROI(roi) from exc

    def fold_summary(self, held_out: str) -> dict[str, Any]:
        entry = self._folds[held_out]
        return {
            "held_out": held_out,
            "training_specimens": list(entry["training_specimens"]),
            "training_rois": int(entry["training_rois"]),
            "test_rois": int(entry["test_rois"]),
            "se_offset_fraction": float(entry["se_offset"]),
            "se_offset_pp": float(entry["se_offset"]) * 100.0,
            "base_parameters": {v: {"threshold": (None if p[0] is None else float(p[0])), "polarity": "bright" if p[1] else "dark"} for v, p in entry["base_parameters"].items()},
            "decision_threshold": float(entry["config"]["mask_threshold"]),
            "method": entry["config"]["method"],
        }

    def folds_public(self) -> list[dict[str, Any]]:
        self.ensure_ready()
        names = sorted({r["specimen"] for r in self.regions})
        return [self.fold_summary(n) for n in names]

    def roi_meta(self, roi: str) -> dict[str, Any]:
        self.ensure_ready()
        region = self._region(roi)
        fold = self.fold_summary(region["specimen"])
        h, w = region["crop_yxhw"][-2:]
        views: dict[str, Any] = {}
        index_views = region["views"]
        for view in ("bse_low", "se_low", "bse_high", "se_high"):
            meta = VIEW_META[view]
            raw = index_views.get(view, {})
            dwell = float(raw["dwell_s"]) if "dwell_s" in raw else None
            entry = {
                "view": view,
                "view_label": meta["view_label"],
                "detector": meta["detector"],
                "in_frozen_v1": bool(meta["in_frozen_v1"]),
                "role": meta["role"],
                "role_text": meta["role_text"],
                "dwell_s": dwell,
                "dwell_us": (dwell * 1e6) if dwell is not None else None,
                "file_id": raw.get("file_id"),
                "available_in_index": view in index_views,
            }
            if meta["in_frozen_v1"] and dwell is not None:
                entry["step_cost_proxy"] = float(view_cost(region, view))
                entry["source_file"] = f"images/{roi}__{view}.npy"
                entry["pixel_count"] = int(h * w)
            else:
                entry["step_cost_proxy"] = None
                entry["source_file"] = None
                entry["pixel_count"] = None
            views[view] = entry
        return {
            "roi": roi,
            "specimen": region["specimen"],
            "roi_label": roi[len(region["specimen"]) + 1 :] if roi.startswith(region["specimen"] + "_") else roi,
            "held_out_fold": region["specimen"],
            "held_out_specimen": region["specimen"],
            "training_specimens": fold["training_specimens"],
            "se_offset_fraction": fold["se_offset_fraction"],
            "se_offset_pp": fold["se_offset_pp"],
            "method": METHOD_NAME,
            "policy": POLICY_NAME,
            "result_version": RESULT_VERSION,
            "crop_yxhw": list(region["crop_yxhw"]),
            "height": int(h),
            "width": int(w),
            "pixel_count": int(h * w),
            "original_hw": list(region["original_hw"]),
            "views": views,
            "scale_note": NO_PHYSICAL_SCALE_NOTE,
        }

    def rois_public(self) -> list[dict[str, Any]]:
        return [self.roi_meta(r["roi"]) for r in self.regions]

    def meta_public(self) -> dict[str, Any]:
        self.ensure_ready()
        specimens: dict[str, list[str]] = {}
        for region in self.regions:
            specimens.setdefault(region["specimen"], []).append(region["roi"])
        return {
            "workbench_version": WORKBENCH_VERSION,
            "engine_version": ENGINE_VERSION_LABEL,
            "project": "METRIX — Reliability-Aware SEM Metrology Workbench",
            "policy": POLICY_NAME,
            "method": METHOD_NAME,
            "result_version": RESULT_VERSION,
            "config": config_dict(self.config),
            "threshold": float(self.config.mask_threshold),
            "escalate": bool(self.config.escalate),
            "abstain": bool(self.config.abstain),
            "se_offset_enabled": bool(self.config.se_offset),
            "tolerance_pp": self.tolerance_pp,
            "dataset": {
                "kind": "Standard starter subset (processed 1024x1024 registered crops)",
                "synthetic": bool(getattr(self.dataset, "synthetic", False)),
                "n_specimens": len(specimens),
                "n_rois": len(self.regions),
                "specimens": [{"specimen": s, "rois": rois} for s, rois in specimens.items()],
                "data_dir": str(self.paths.data_dir),
                "read_only": True,
                "physical_scale": "not available / unverified — pixel dimensions only; no scale bar shown",
            },
            "results_dir": str(self.paths.results_dir),
            "cost": {"units": COST_UNITS, "formula": COST_FORMULA, "note": COST_NOTE},
            "folds": self.folds_public(),
            "views": {
                v: {
                    "view_label": VIEW_META[v]["view_label"],
                    "detector": VIEW_META[v]["detector"],
                    "in_frozen_v1": VIEW_META[v]["in_frozen_v1"],
                    "role_text": VIEW_META[v]["role_text"],
                }
                for v in ("bse_low", "se_low", "bse_high", "se_high")
            },
            "engine": {
                "version": ENGINE_VERSION_LABEL,
                "package": "metrix-reliable-sem",
                "package_version": ENGINE_PACKAGE_VERSION,
                "policy_version": "frozen METRIX v1 (frozen 2026-12-16, docs/v1-freeze.md)",
                "module": "src/reliable_sem/v1_final.py",
                "functions": ["fit_final_v1", "FinalV1Model.evidence", "decide_final", "evaluate_final_decision"],
                "fold_logic": "scripts/run_outer.py (specimen-held-out folds, guarded training labels)",
                "cache": dict(self.cache_status),
                "verification_vs_frozen_rows": {
                    "available": self.verification.get("available", False),
                    "checked": self.verification.get("checked", 0),
                    "matched": self.verification.get("matched", 0),
                    "mismatches": len(self.verification.get("mismatches", [])),
                    "source": self.verification.get("source"),
                },
            },
            "disclosures": [
                "Frozen METRIX v1 is read-only; the workbench does not refit, retune or overwrite frozen results.",
                "1 - IoU is cross-detector mask disagreement ('D'), not an error estimate, confidence probability or uncertainty interval.",
                "SE-high is not part of frozen METRIX v1 and is shown as unavailable / not implemented.",
                "Cost is a dwell-based proxy (dwell_s * 1e6 * pixel_count), not measured acquisition time or electron dose.",
                "No verified physical scale is available for the processed crops; no physical scale bar is displayed.",
                "Frozen outer results were previously exposed (see Benchmark tab); they are retrospective, not pristine held-out confirmation.",
            ],
        }

    # ------------------------------------------------------------------ replay sessions

    def get_session(self, sid: str) -> ReplaySession:
        try:
            return self._sessions[sid]
        except KeyError as exc:
            raise KeyError(f"Unknown replay session: {sid}") from exc

    def _prune_sessions(self) -> None:
        if len(self._sessions) > 250:
            for old in sorted(self._sessions.values(), key=lambda s: s.created_at)[:50]:
                self._sessions.pop(old.sid, None)

    def create_session(self, roi: str, sid: str | None = None) -> ReplaySession:
        with self.lock:
            self.ensure_ready()
            self._region(roi)  # validate
            self._prune_sessions()
            if sid is None or sid in self._sessions:
                sid = uuid.uuid4().hex[:12]
            session = ReplaySession(sid=sid, roi=roi, created_at=time.time())
            self._sessions[sid] = session
            return session

    def reset(self, sid: str) -> ReplaySession:
        with self.lock:
            old = self.get_session(sid)
            session = ReplaySession(sid=sid, roi=old.roi, created_at=old.created_at, epoch=old.epoch + 1)
            self._sessions[sid] = session
            return session

    def start(self, roi: str, sid: str | None = None) -> ReplaySession:
        """Create a fresh session for ``roi`` and acquire the mandatory first view (BSE-low)."""
        with self.lock:
            session = self.create_session(roi, sid=sid)
            return self.step(session)

    def request_view(self, sid: str, view: str) -> dict[str, Any]:
        """Explicit manual acquisition request. Only policy-permitted next views succeed."""
        with self.lock:
            session = self.get_session(sid)
            if view == "se_high":
                raise PolicyViolation(
                    "se_high is not part of frozen METRIX v1 (unavailable / not implemented). "
                    "The frozen policy only ever requests bse_low, se_low and (if D_low > T) bse_high."
                )
            if view not in POLICY_VIEWS:
                raise PolicyViolation(f"Unknown or non-policy view: {view}")
            if view in session.acquired:
                return self.public_state(session)
            next_expected = {"ready": "bse_low", "awaiting_se_low": "se_low", "awaiting_bse_high": "bse_high"}.get(session.state)
            if next_expected != view:
                if session.state == "decided":
                    raise PolicyViolation(
                        f"Policy already terminated with {session.decision_kind}; no further acquisition is permitted "
                        "(se_high is not part of frozen v1)."
                    )
                raise PolicyViolation(
                    f"View '{view}' is not the policy's next request; frozen v1 next requires '{next_expected}'."
                )
            return self.step(session)

    def _acquire(self, session: ReplaySession, view: str) -> dict[str, Any]:
        """Acquire one view: add its cost and return public observation metadata.

        Image pixels are read lazily by the evidence step (``NormalizedStore(view)``), which
        is why the guarded-access tests can prove an unacquired view is never touched.
        """
        if view in session.acquired:
            raise PolicyViolation(f"View '{view}' was already acquired (cached re-read is free).")
        region = self._region(session.roi)
        meta = VIEW_META[view]
        raw = region["views"].get(view)
        if raw is None or view not in POLICY_VIEWS:
            raise PolicyViolation(f"View '{view}' is not available to the frozen policy.")
        h, w = region["crop_yxhw"][-2:]
        step_cost = float(view_cost(region, view))
        session.acquired.append(view)
        session.cumulative_cost += step_cost
        session.step_index += 1
        obs = {
            "view": view,
            "view_label": meta["view_label"],
            "detector": meta["detector"],
            "dwell_s": float(raw["dwell_s"]),
            "dwell_us": float(raw["dwell_s"]) * 1e6,
            "file_id": raw.get("file_id"),
            "width": int(w),
            "height": int(h),
            "pixel_count": int(h * w),
            "source_file": f"images/{session.roi}__{view}.npy",
            "step": session.step_index,
            "step_cost_proxy": step_cost,
            "cumulative_cost_proxy": float(session.cumulative_cost),
        }
        session.observations.append(obs)
        return obs

    def _step1_evidence(self, session: ReplaySession) -> dict[str, Any]:
        """Build the Stage-1 evidence using ONLY the acquired views (bse_low, se_low)."""
        model = self._fold_model_for_roi(session.roi)
        region = self._region(session.roi)
        acquired = set(session.acquired) & {"bse_low", "se_low", "bse_high"}
        nan = float("nan")
        masks: dict[str, np.ndarray] = {}
        for view in ("bse_low", "se_low", "bse_high"):
            if view in acquired:
                # Engine's own predictor; store(roi, view) is the ONLY pixel access here.
                masks[view] = model.base.predict_mask(self.store(session.roi, view), view)
        low_mask = masks.get("bse_low")
        se_mask = masks.get("se_low")
        high_mask = masks.get("bse_high")
        low_pred = float(low_mask.mean()) if low_mask is not None else nan
        se_raw = float(se_mask.mean()) if se_mask is not None else nan
        se_pred = model._se_fraction(se_raw) if se_mask is not None else nan
        high_pred = float(high_mask.mean()) if high_mask is not None else nan
        low_iou = iou(low_mask, se_mask) if (low_mask is not None and se_mask is not None) else nan
        high_iou = iou(high_mask, se_mask) if (high_mask is not None and se_mask is not None) else nan
        fused_low = 0.5 * (low_pred + se_pred) if (not math.isnan(low_pred) and not math.isnan(se_pred)) else nan
        fused_high = 0.5 * (high_pred + se_pred) if (not math.isnan(high_pred) and not math.isnan(se_pred)) else nan
        partial = FinalEvidence(
            roi=session.roi,
            specimen=region["specimen"],
            low_pred=low_pred,
            se_raw=se_raw,
            se_pred=se_pred,
            high_pred=high_pred,
            fused_low_se=fused_low,
            fused_high_se=fused_high,
            mask_iou_low_se=float(low_iou),
            mask_risk_low_se=float(1.0 - low_iou),
            mask_iou_high_se=float(high_iou),
            mask_risk_high_se=float(1.0 - high_iou),
            low_cost=float(view_cost(region, "bse_low")) if "bse_low" in acquired else nan,
            se_cost=float(view_cost(region, "se_low")) if "se_low" in acquired else nan,
            high_cost=float(view_cost(region, "bse_high")) if "bse_high" in acquired else nan,
            low_mask=low_mask,  # type: ignore[arg-type]
            se_mask=se_mask,  # type: ignore[arg-type]
            high_mask=high_mask,  # type: ignore[arg-type]
        )
        return {"model": model, "partial": partial}

    def step(self, session: ReplaySession) -> ReplaySession:
        with self.lock:
            session.last_was_noop = False
            if session.state == "decided":
                session.last_was_noop = True
                return session
            if session.state == "ready":
                self._acquire(session, "bse_low")
                session.state = "awaiting_se_low"
                obs = session.observations[-1]
                session.history.append(
                    {
                        "step": session.step_index,
                        "action": "ACQUIRE",
                        "view": "bse_low",
                        "title": "Acquire BSE-low",
                        "policy_basis": "Frozen v1 always starts with BSE-low (low-dwell BSE).",
                        "observation": dict(obs),
                        "evidence": None,
                        "decision": None,
                        "state_after": session.state,
                        "cost": {
                            "step_cost_proxy": obs["step_cost_proxy"],
                            "cumulative_cost_proxy": obs["cumulative_cost_proxy"],
                            "units": COST_UNITS,
                        },
                    }
                )
                return session
            if session.state == "awaiting_se_low":
                self._acquire(session, "se_low")
                obs = session.observations[-1]
                built = self._step1_evidence(session)
                model: FinalV1Model = built["model"]
                partial: FinalEvidence = built["partial"]
                # Engine's own decision function. With bse_high not acquired its high-stage
                # fields are NaN; decide_final only reads them if D_low > T, in which case
                # its "request bse_high" branch is our REQUEST state (cost there is not used).
                dec = decide_final(partial, model.config)
                threshold = float(model.config.mask_threshold)
                d_low = float(partial.mask_risk_low_se)
                stage1 = {
                    "low_pred": float(partial.low_pred),
                    "se_raw": float(partial.se_raw),
                    "se_pred": float(partial.se_pred),
                    "se_offset": float(model.se_offset),
                    "fused_low_se": float(partial.fused_low_se),
                    "mask_iou_low_se": float(partial.mask_iou_low_se),
                    "mask_risk_low_se": d_low,
                    "threshold": threshold,
                }
                session.stage1 = stage1
                gate_passed = dec["reason"] == "accept_low_se_mask_agree"
                if gate_passed:
                    session.state = "decided"
                    session.decision_kind = "ACCEPT"
                    session.final_decision = dict(dec)
                    session.displayed_mask_view = "bse_low"
                    decision_public = self._decision_public_accept_low(dec, partial, threshold)
                    evidence_public: dict[str, Any] = {
                        "stage": "low+se",
                        "fractions_reported": True,
                        "bse_low_fraction": stage1["low_pred"],
                        "se_low_raw_fraction": stage1["se_raw"],
                        "se_low_offset": stage1["se_offset"],
                        "se_low_calibrated_fraction": stage1["se_pred"],
                        "fused_low_se": stage1["fused_low_se"],
                        "D_low": d_low,
                        "iou_low_se": stage1["mask_iou_low_se"],
                        "threshold": threshold,
                        "gate_passed": True,
                        "gate_rule": "D_low <= T -> ACCEPT at Stage 1",
                    }
                else:
                    session.state = "awaiting_bse_high"
                    session.decision_kind = "REQUEST"
                    session.displayed_mask_view = "bse_low"
                    decision_public = {
                        "action": "REQUEST",
                        "final": False,
                        "accepted": None,
                        "reason": "request_bse_high_low_se_mask_disagree",
                        "reason_note": "Workbench intermediate step name. The frozen policy requests bse_high because D_low > T; its final reason code is emitted after BSE-high.",
                        "stage": "low+se",
                        "next_view": "bse_high",
                        "next_view_label": "BSE-high",
                        "requested": list(session.acquired),
                        "D_at_stop": d_low,
                        "threshold": threshold,
                        "trigger": f"D_low = {d_low:.4f} > T = {threshold:.2f}",
                    }
                    evidence_public = {
                        "stage": "low+se",
                        "fractions_reported": False,
                        "fractions_note": "Candidate fraction values are withheld: D_low > T, region unresolved (policy requested BSE-high).",
                        "D_low": d_low,
                        "iou_low_se": stage1["mask_iou_low_se"],
                        "threshold": threshold,
                        "gate_passed": False,
                        "gate_rule": "D_low > T -> REQUEST bse_high (Stage-1 candidate withheld)",
                    }
                session.history.append(
                    {
                        "step": session.step_index,
                        "action": "ACQUIRE",
                        "view": "se_low",
                        "title": "Acquire SE-low, then Stage-1 gate",
                        "policy_basis": "Frozen v1 always requests SE-low before the first acceptance gate; D_low = 1 - IoU(BSE-low mask, SE-low mask).",
                        "observation": dict(obs),
                        "evidence": evidence_public,
                        "decision": decision_public,
                        "state_after": session.state,
                        "cost": {
                            "step_cost_proxy": obs["step_cost_proxy"],
                            "cumulative_cost_proxy": obs["cumulative_cost_proxy"],
                            "units": COST_UNITS,
                        },
                    }
                )
                return session
            if session.state == "awaiting_bse_high":
                self._acquire(session, "bse_high")
                obs = session.observations[-1]
                model = self._fold_model_for_roi(session.roi)
                region = self._region(session.roi)
                # All policy views are now acquired: call the engine's full evidence + decision.
                evidence = model.evidence(region, self.store)
                dec = decide_final(evidence, model.config)
                threshold = float(model.config.mask_threshold)
                d_high = float(evidence.mask_risk_high_se)
                stage2 = {
                    "high_pred": float(evidence.high_pred),
                    "fused_high_se": float(evidence.fused_high_se),
                    "mask_iou_high_se": float(evidence.mask_iou_high_se),
                    "mask_risk_high_se": d_high,
                    "threshold": threshold,
                }
                session.stage2 = stage2
                session.state = "decided"
                session.final_decision = dict(dec)
                session.displayed_mask_view = "bse_high"
                if dec["accepted"]:
                    session.decision_kind = "ACCEPT"
                    decision_public = self._decision_public_accept_high(dec, evidence, threshold)
                    evidence_public = {
                        "stage": "high+se",
                        "fractions_reported": True,
                        "bse_high_fraction": stage2["high_pred"],
                        "se_low_raw_fraction": float(evidence.se_raw),
                        "se_low_offset": float(model.se_offset),
                        "se_low_calibrated_fraction": float(evidence.se_pred),
                        "fused_high_se": stage2["fused_high_se"],
                        "D_low": float(evidence.mask_risk_low_se),
                        "D_high": d_high,
                        "iou_high_se": stage2["mask_iou_high_se"],
                        "threshold": threshold,
                        "gate_passed": True,
                        "gate_rule": "D_high <= T -> ACCEPT at Stage 2",
                    }
                else:
                    session.decision_kind = "ABSTAIN"
                    decision_public = {
                        "action": "ABSTAIN",
                        "final": True,
                        "accepted": False,
                        "reason": dec["reason"],
                        "stage": dec["stop_stage"],
                        "next_view": None,
                        "requested": dec["requested"].split(";"),
                        "D_at_stop": d_high,
                        "threshold": threshold,
                        "trigger": f"D_high = {d_high:.4f} > T = {threshold:.2f} -> ABSTAIN",
                    }
                    evidence_public = {
                        "stage": "high+se",
                        "fractions_reported": False,
                        "fractions_note": "Candidate fraction values are withheld: region ended in ABSTAIN. No accepted measurement is reported in observation mode.",
                        "D_low": float(evidence.mask_risk_low_se),
                        "D_high": d_high,
                        "iou_high_se": stage2["mask_iou_high_se"],
                        "threshold": threshold,
                        "gate_passed": False,
                        "gate_rule": "D_high > T -> ABSTAIN (all candidate estimates withheld)",
                    }
                session.history.append(
                    {
                        "step": session.step_index,
                        "action": "ACQUIRE",
                        "view": "bse_high",
                        "title": "Acquire BSE-high, then Stage-2 gate",
                        "policy_basis": "D_low > T: frozen v1 requested BSE-high. D_high = 1 - IoU(BSE-high mask, SE-low mask).",
                        "observation": dict(obs),
                        "evidence": evidence_public,
                        "decision": decision_public,
                        "state_after": session.state,
                        "cost": {
                            "step_cost_proxy": obs["step_cost_proxy"],
                            "cumulative_cost_proxy": obs["cumulative_cost_proxy"],
                            "units": COST_UNITS,
                        },
                    }
                )
                return session
            raise RuntimeError(f"Unexpected replay state: {session.state}")  # pragma: no cover

    @staticmethod
    def _decision_public_accept_low(dec: dict[str, Any], ev: FinalEvidence, threshold: float) -> dict[str, Any]:
        return {
            "action": "ACCEPT",
            "final": True,
            "accepted": True,
            "reason": dec["reason"],
            "stage": dec["stop_stage"],
            "next_view": None,
            "requested": dec["requested"].split(";"),
            "D_at_stop": float(dec["risk_at_stop_pp"]) / 100.0,
            "threshold": threshold,
            "trigger": f"D_low = {ev.mask_risk_low_se:.4f} <= T = {threshold:.2f} -> ACCEPT at Stage 1",
        }

    @staticmethod
    def _decision_public_accept_high(dec: dict[str, Any], ev: FinalEvidence, threshold: float) -> dict[str, Any]:
        return {
            "action": "ACCEPT",
            "final": True,
            "accepted": True,
            "reason": dec["reason"],
            "stage": dec["stop_stage"],
            "next_view": None,
            "requested": dec["requested"].split(";"),
            "D_at_stop": float(dec["risk_at_stop_pp"]) / 100.0,
            "threshold": threshold,
            "trigger": f"D_high = {ev.mask_risk_high_se:.4f} <= T = {threshold:.2f} -> ACCEPT at Stage 2",
        }

    def auto(self, session: ReplaySession, max_steps: int = 6) -> ReplaySession:
        with self.lock:
            for _ in range(max_steps):
                if session.state == "decided":
                    break
                self.step(session)
            return session

    # ------------------------------------------------------------------ public state

    def public_state(self, session: ReplaySession, include_internal: bool = False) -> dict[str, Any]:
        with self.lock:
            region = self._region(session.roi)
            model = self._fold_model_for_roi(session.roi)
            fold = self.fold_summary(region["specimen"])
            threshold = float(model.config.mask_threshold)
            acquired = list(session.acquired)
            state = session.state
            # ---- reliability facts available from observation state only
            s1 = session.stage1 or {}
            s2 = session.stage2 or {}
            d_low = s1.get("mask_risk_low_se")
            d_high = s2.get("mask_risk_high_se") if "bse_high" in acquired else None
            iou_low = s1.get("mask_iou_low_se")
            iou_high = s2.get("mask_iou_high_se") if "bse_high" in acquired else None
            if state == "decided":
                d_at_stop = float(session.final_decision["risk_at_stop_pp"]) / 100.0
                rel_score = float(session.final_decision["reliability_score"])
                risk_pp = float(session.final_decision["risk_at_stop_pp"])
                stop_gate = "low" if session.final_decision["stop_stage"] == "low+se" else "high"
            elif state == "awaiting_bse_high":
                d_at_stop = float(d_low)
                rel_score = 1.0 - float(d_low)
                risk_pp = 100.0 * float(d_low)
                stop_gate = "low"
            else:
                d_at_stop = None
                rel_score = None
                risk_pp = None
                stop_gate = None
            # ---- decision
            decision_public = self._decision_public(session, model, threshold)
            # ---- measurement
            measurement = self._measurement_public(session, model, region, s1, s2)
            # ---- displayed mask
            displayed_mask = self._displayed_mask_public(session, s1, s2)
            # ---- reliability panel
            reliability = self._reliability_public(
                session, threshold, d_low, iou_low, d_high, iou_high, d_at_stop, rel_score, risk_pp, stop_gate
            )
            views_status = []
            for view in ("bse_low", "se_low", "bse_high", "se_high"):
                meta = VIEW_META[view]
                if view not in POLICY_VIEWS:
                    status = "not_implemented"
                elif view in acquired:
                    status = "acquired"
                elif state == "awaiting_bse_high" and view == "bse_high":
                    status = "requested"
                else:
                    status = "not_acquired"
                views_status.append(
                    {
                        "view": view,
                        "view_label": meta["view_label"],
                        "detector": meta["detector"],
                        "status": status,
                        "in_frozen_v1": bool(meta["in_frozen_v1"]),
                        "role_text": meta["role_text"],
                    }
                )
            payload: dict[str, Any] = {
                "session_id": session.sid,
                "roi": session.roi,
                "specimen": region["specimen"],
                "state": state,
                "decided": state == "decided",
                "decision_kind": session.decision_kind,
                "state_version": session.step_index,
                "epoch": session.epoch,
                "policy": POLICY_NAME,
                "method": METHOD_NAME,
                "result_version": RESULT_VERSION,
                "threshold": threshold,
                "tolerance_pp": self.tolerance_pp,
                "mode": "observation",
                "fold": fold,
                "cost": {
                    "cumulative_cost_proxy": float(session.cumulative_cost),
                    "units": COST_UNITS,
                    "formula": COST_FORMULA,
                    "note": COST_NOTE,
                    "crop_pixel_count": int(region["crop_yxhw"][-2] * region["crop_yxhw"][-1]),
                },
                "acquired": acquired,
                "observations": [dict(o) for o in session.observations],
                "views_status": views_status,
                "decision": decision_public,
                "measurement": measurement,
                "reliability": reliability,
                "displayed_mask": displayed_mask,
                "history": [self._copy_json(h) for h in session.history],
                "observation_only_note": (
                    "Observation state only: acquired views, label-free evidence and policy decisions. "
                    "No reference labels, errors or counterfactual outcomes are present here."
                ),
                "last_was_noop": bool(session.last_was_noop),
            }
            if state == "decided":
                payload["next_action"] = "none_policy_terminated"
            elif state == "ready":
                payload["next_action"] = "acquire_bse_low"
            elif state == "awaiting_se_low":
                payload["next_action"] = "acquire_se_low"
            elif state == "awaiting_bse_high":
                payload["next_action"] = "acquire_bse_high"
            if include_internal:
                payload["_internal_final_decision"] = session.final_decision
            return payload

    @staticmethod
    def _copy_json(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: ObservationEngine._copy_json(v) for k, v in value.items()}
        if isinstance(value, list):
            return [ObservationEngine._copy_json(v) for v in value]
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        return value

    def _decision_public(self, session: ReplaySession, model: FinalV1Model, threshold: float) -> dict[str, Any] | None:
        state = session.state
        if state in ("ready", "awaiting_se_low"):
            return None
        if state == "awaiting_bse_high":
            d_low = float(session.stage1["mask_risk_low_se"])
            return {
                "action": "REQUEST",
                "final": False,
                "accepted": None,
                "reason": "request_bse_high_low_se_mask_disagree",
                "reason_note": "Workbench intermediate step name. Final engine reason codes are emitted only after the policy terminates.",
                "stage": "low+se",
                "next_view": "bse_high",
                "next_view_label": "BSE-high",
                "requested": list(session.acquired),
                "D_at_stop": d_low,
                "threshold": threshold,
                "trigger": f"D_low = {d_low:.4f} > T = {threshold:.2f} -> REQUEST BSE-high",
            }
        dec = session.final_decision or {}
        action = "ACCEPT" if dec.get("accepted") else "ABSTAIN"
        public = {
            "action": action,
            "final": True,
            "accepted": bool(dec.get("accepted")),
            "reason": dec.get("reason"),
            "stage": dec.get("stop_stage"),
            "next_view": None,
            "requested": str(dec.get("requested", "")).split(";"),
            "D_at_stop": float(dec.get("risk_at_stop_pp", float("nan"))) / 100.0,
            "threshold": threshold,
            "trigger": (
                ("D_low" if dec.get("stop_stage") == "low+se" else "D_high")
                + f" = {float(dec.get('risk_at_stop_pp', float('nan'))) / 100.0:.4f} "
                + ("<= " if dec.get("accepted") else "> ")
                + f"T = {threshold:.2f} -> {action}"
            ),
        }
        if dec.get("accepted"):
            public["prediction_fraction"] = float(dec["prediction_fraction"])
        return public

    def _measurement_public(
        self,
        session: ReplaySession,
        model: FinalV1Model,
        region: dict[str, Any],
        s1: dict[str, Any],
        s2: dict[str, Any],
    ) -> dict[str, Any]:
        state = session.state
        if state == "ready":
            return {
                "status": "pending",
                "fraction": None,
                "percent": None,
                "note": "No view acquired yet. Frozen v1 starts by acquiring BSE-low; no estimate is reported before the acceptance gate.",
            }
        if state == "awaiting_se_low":
            return {
                "status": "pending",
                "fraction": None,
                "percent": None,
                "note": "BSE-low acquired. Frozen v1 always requests SE-low before the first acceptance gate; no estimate is accepted or reported yet.",
            }
        if state == "awaiting_bse_high":
            return {
                "status": "withheld_pending_escalation",
                "fraction": None,
                "percent": None,
                "note": (
                    f"D_low = {s1['mask_risk_low_se']:.4f} > T = {s1['threshold']:.2f}: policy requested BSE-high. "
                    "The Stage-1 candidate estimate is withheld while the region is unresolved and is not an accepted measurement."
                ),
            }
        dec = session.final_decision or {}
        if dec.get("accepted"):
            mask_view = dec.get("mask_view", "low")
            if mask_view == "low":
                components = {
                    "bse_low_fraction": s1["low_pred"],
                    "se_low_raw_fraction": s1["se_raw"],
                    "se_low_offset": s1["se_offset"],
                    "se_low_calibrated_fraction": s1["se_pred"],
                    "bse_high_fraction": None,
                    "bse_high_note": "N/A — BSE-high was not requested (Stage 1 accepted).",
                }
                estimator = "Stage-1 fused fraction = mean(BSE-low raw Otsu fraction, SE-low raw Otsu fraction + training-fold SE offset)"
                fusion = "fused_low_se"
            else:
                components = {
                    "bse_low_fraction": s1["low_pred"],
                    "se_low_raw_fraction": s1["se_raw"],
                    "se_low_offset": s1["se_offset"],
                    "se_low_calibrated_fraction": s1["se_pred"],
                    "bse_high_fraction": s2["high_pred"],
                }
                estimator = "Stage-2 fused fraction = mean(BSE-high raw Otsu fraction, SE-low raw Otsu fraction + training-fold SE offset)"
                fusion = "fused_high_se"
            mask_view = "bse_high" if dec.get("mask_view") == "high" else "bse_low"
            mask_area = float(self._get_mask(session.roi, mask_view).mean())
            fused = float(dec["prediction_fraction"])
            return {
                "status": "accepted",
                "fraction": fused,
                "percent": 100.0 * fused,
                "units": "area fraction of eutectic carbide in the ROI (0-1 fraction; percent = 100 x fraction)",
                "estimator": estimator,
                "fusion_field": fusion,
                "components": components,
                "fusion_note": (
                    "The accepted measurement is the FUSED fraction (two-detector mean). It is not the area of one displayed mask: "
                    f"fused = {100.0 * fused:.2f}%, displayed BSE mask area = {100.0 * mask_area:.2f}%. "
                    "The displayed segmentation is the BSE mask of the stopping stage; the SE-low mask is a separate cross-detector mask."
                ),
                "accepted_measurement": True,
            }
        return {
            "status": "withheld",
            "fraction": None,
            "percent": None,
            "note": (
                "Policy ABSTAINED after BSE-high (D_high > T). No accepted measurement is reported; candidate fraction estimates "
                "are withheld in observation mode. Reference comparison and counterfactual candidates are available only in "
                "Evaluation mode (retrospective)."
            ),
            "accepted_measurement": False,
        }

    def _displayed_mask_public(
        self, session: ReplaySession, s1: dict[str, Any], s2: dict[str, Any]
    ) -> dict[str, Any]:
        state = session.state
        if state == "ready" or session.displayed_mask_view is None:
            return {"view": None, "available": False, "note": "No view acquired yet."}
        view = session.displayed_mask_view
        model = self._fold_model_for_roi(session.roi)
        if state == "decided" and session.final_decision and session.final_decision.get("accepted"):
            fused = float(session.final_decision["prediction_fraction"])
            mask = self._get_mask(session.roi, view)
            return {
                "view": view,
                "view_label": VIEW_META[view]["view_label"],
                "available": True,
                "source": MASK_SOURCE_TEXT[view],
                "is_accepted_mask": True,
                "mask_area_fraction": float(mask.mean()),
                "mask_area_percent": 100.0 * float(mask.mean()),
                "fused_measurement_fraction": fused,
                "note": (
                    f"Reported segmentation = {VIEW_META[view]['view_label']} Otsu mask (the BSE mask of the stopping stage pair). "
                    f"Mask covers {100.0 * float(mask.mean()):.2f}% of pixels; accepted FUSED fraction is {100.0 * fused:.2f}%."
                ),
            }
        if state == "decided" and session.decision_kind == "ABSTAIN":
            return {
                "view": view,
                "view_label": VIEW_META[view]["view_label"],
                "available": True,
                "source": MASK_SOURCE_TEXT[view],
                "is_accepted_mask": False,
                "mask_area_fraction": None,
                "fused_measurement_fraction": None,
                "note": (
                    f"Region ABSTAINED: no accepted segmentation or measurement. Showing the last-stage {VIEW_META[view]['view_label']} Otsu mask "
                    "for inspection only; its area fraction is withheld with the other candidate values."
                ),
            }
        return {
            "view": view,
            "view_label": VIEW_META[view]["view_label"],
            "available": True,
            "source": MASK_SOURCE_TEXT[view],
            "is_accepted_mask": False,
            "mask_area_fraction": None,
            "fused_measurement_fraction": None,
            "note": (
                f"Segmentation of the acquired {VIEW_META[view]['view_label']} view for inspection. No accepted measurement yet."
            ),
        }

    def _reliability_public(
        self,
        session: ReplaySession,
        threshold: float,
        d_low: float | None,
        iou_low: float | None,
        d_high: float | None,
        iou_high: float | None,
        d_at_stop: float | None,
        rel_score: float | None,
        risk_pp: float | None,
        stop_gate: str | None,
    ) -> dict[str, Any]:
        state = session.state
        low_available = d_low is not None
        high_available = d_high is not None
        if low_available:
            low_gate = (
                f"D_low <= T ({threshold:.2f}) -> gate passed (accept at Stage 1)"
                if d_low <= threshold
                else f"D_low > T ({threshold:.2f}) -> gate failed, policy requests BSE-high"
            )
        else:
            low_gate = None
        if high_available:
            high_gate = (
                f"D_high <= T ({threshold:.2f}) -> gate passed (accept at Stage 2)"
                if d_high <= threshold
                else f"D_high > T ({threshold:.2f}) -> gate failed (ABSTAIN)"
            )
        else:
            high_gate = None
        if state == "decided":
            stop_def = (
                "Disagreement compared with T at the stopping gate (D_high, Stage 2)."
                if stop_gate == "high"
                else "Disagreement compared with T at the stopping gate (D_low, Stage 1)."
            )
            score_def = "1 - D_at_stop (engine field reliability_score): cross-detector mask agreement at the stop gate. NOT a confidence probability."
            risk_def = "Engine field risk_at_stop_pp = 100 x D_at_stop: mask disagreement expressed in percent. NOT an error probability or expected error."
        elif state == "awaiting_bse_high":
            stop_def = "Current gate only (D_low). The policy has not stopped: it requested BSE-high; the final gate will use D_high."
            score_def = "1 - D_low at the current gate (provisional; policy has not stopped). NOT a confidence probability."
            risk_def = "100 x D_low at the current gate (provisional; policy has not stopped). NOT an error probability."
        else:
            stop_def = "N/A — no acceptance gate has been evaluated yet."
            score_def = "N/A — no acceptance gate has been evaluated yet."
            risk_def = "N/A — no acceptance gate has been evaluated yet."
        indicators = [
            {
                "key": "mask_iou_low_se",
                "symbol": "IoU(BSE-low, SE-low)",
                "value": iou_low,
                "available": low_available,
                "unit": "intersection-over-union (0-1)",
                "definition": "Intersection-over-union of the Otsu BSE-low and Otsu SE-low carbide masks on the registered ROI (engine mask_iou_low_se = 1 - D_low).",
                "gate": None,
                "na_reason": None if low_available else "SE-low not acquired yet: low-stage cross-detector IoU not defined.",
            },
            {
                "key": "mask_risk_low_se",
                "symbol": "D_low = 1 - IoU(BSE-low, SE-low)",
                "value": d_low,
                "available": low_available,
                "unit": "disagreement (0-1)",
                "definition": DISAGREEMENT_DEFINITION + " Engine field: mask_risk_low_se (Stage-1 gate quantity).",
                "gate": low_gate,
                "na_reason": None if low_available else "SE-low not acquired yet: low-stage mask disagreement not defined.",
            },
            {
                "key": "mask_iou_high_se",
                "symbol": "IoU(BSE-high, SE-low)",
                "value": iou_high,
                "available": high_available,
                "unit": "intersection-over-union (0-1)",
                "definition": "Intersection-over-union of the Otsu BSE-high and Otsu SE-low carbide masks (engine mask_iou_high_se = 1 - D_high). Available only after BSE-high is acquired.",
                "gate": None,
                "na_reason": None if high_available else "N/A — BSE-high not acquired (the Stage-2 gate is only evaluated if D_low > T and BSE-high is then acquired).",
            },
            {
                "key": "mask_risk_high_se",
                "symbol": "D_high = 1 - IoU(BSE-high, SE-low)",
                "value": d_high,
                "available": high_available,
                "unit": "disagreement (0-1)",
                "definition": DISAGREEMENT_DEFINITION + " Engine field: mask_risk_high_se (Stage-2 gate quantity).",
                "gate": high_gate,
                "na_reason": None if high_available else "N/A — BSE-high not acquired; Stage-2 mask disagreement not available.",
            },
            {
                "key": "d_at_stop",
                "symbol": "D at gate / stop",
                "value": d_at_stop,
                "available": d_at_stop is not None,
                "unit": "disagreement (0-1)",
                "definition": stop_def,
                "gate": None,
                "na_reason": None if d_at_stop is not None else "N/A — no acceptance gate evaluated yet.",
            },
            {
                "key": "reliability_score",
                "symbol": "1 - D at gate (engine reliability_score)",
                "value": rel_score,
                "available": rel_score is not None,
                "unit": "mask agreement (0-1)",
                "definition": score_def,
                "gate": None,
                "na_reason": None if rel_score is not None else "N/A — no acceptance gate evaluated yet.",
            },
            {
                "key": "risk_at_stop_pp",
                "symbol": "100 x D at gate (engine risk_at_stop_pp)",
                "value": risk_pp,
                "available": risk_pp is not None,
                "unit": "percent (100 x disagreement)",
                "definition": risk_def,
                "gate": None,
                "na_reason": None if risk_pp is not None else "N/A — no acceptance gate evaluated yet.",
            },
            {
                "key": "uncertainty_interval_95",
                "symbol": "95% uncertainty interval",
                "value": None,
                "available": False,
                "unit": None,
                "definition": "Not defined by frozen METRIX v1. No uncertainty interval, confidence bound or error bar is estimated for the reported fraction.",
                "gate": None,
                "na_reason": "N/A — not defined / not estimated by frozen v1.",
            },
            {
                "key": "error_probability",
                "symbol": "Error probability (e.g. P(error > 5 pp))",
                "value": None,
                "available": False,
                "unit": None,
                "definition": "Not estimated by frozen METRIX v1. D is mask disagreement, not a calibrated probability that the measurement is wrong.",
                "gate": None,
                "na_reason": "N/A — not estimated by frozen v1.",
            },
            {
                "key": "se_high_crosscheck",
                "symbol": "SE-high cross-check",
                "value": None,
                "available": False,
                "unit": None,
                "definition": "SE-high is not part of frozen METRIX v1 (not implemented). No SE-high acquisition or indicator exists in this replay.",
                "gate": None,
                "na_reason": "N/A — se_high is not part of frozen v1 (unavailable / not implemented).",
            },
        ]
        return {
            "threshold_T": threshold,
            "definition": DISAGREEMENT_DEFINITION,
            "indicators": indicators,
        }

    # ------------------------------------------------------------------ assets (PNG)

    def _get_mask(self, roi: str, view: str) -> np.ndarray:
        if view not in POLICY_VIEWS:
            raise PolicyViolation(
                "se_high is not part of frozen METRIX v1 (unavailable / not implemented); its segmentation is not exposed."
            )
        key = (roi, view)
        if key not in self._mask_cache:
            self._region(roi)
            model = self._fold_model_for_roi(roi)
            self._mask_cache[key] = model.base.predict_mask(self.store(roi, view), view)
        return self._mask_cache[key]

    def image_array(self, roi: str, view: str) -> np.ndarray:
        if view not in POLICY_VIEWS:
            raise PolicyViolation(
                "se_high is not part of frozen METRIX v1 (unavailable / not implemented); only policy views are exposed."
            )
        self._region(roi)
        arr = np.asarray(self.store.dataset.image(roi, view))
        return arr

    def image_png(self, roi: str, view: str) -> bytes:
        key = ("image", f"{roi}|{view}")
        if key not in self._png_cache:
            arr = self.image_array(roi, view)
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr, mode="L").save(buf, format="PNG")
            self._png_cache[key] = buf.getvalue()
        return self._png_cache[key]

    def mask_png(self, roi: str, view: str) -> bytes:
        key = ("mask", f"{roi}|{view}")
        if key not in self._png_cache:
            mask = self._get_mask(roi, view)
            arr = np.where(mask, 255, 0).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr, mode="L").save(buf, format="PNG")
            self._png_cache[key] = buf.getvalue()
        return self._png_cache[key]

    def overlay_rgba_png(self, roi: str, view: str, color: tuple[int, int, int] = (192, 132, 252)) -> bytes:
        """Transparent purple mask layer for UI overlay (alpha 255 on mask pixels, 0 elsewhere)."""
        key = ("overlay_rgba", f"{roi}|{view}")
        if key not in self._png_cache:
            mask = self._get_mask(roi, view)
            arr = np.zeros((*mask.shape, 4), dtype=np.uint8)
            arr[mask, 0] = color[0]
            arr[mask, 1] = color[1]
            arr[mask, 2] = color[2]
            arr[mask, 3] = 255
            buf = io.BytesIO()
            Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
            self._png_cache[key] = buf.getvalue()
        return self._png_cache[key]

    def composed_overlay_png(self, roi: str, view: str, color: tuple[int, int, int] = (192, 132, 252), alpha: float = 0.55) -> bytes:
        """RGB composite of the acquired view with the predicted mask tinted (used in exports)."""
        key = ("overlay_rgb", f"{roi}|{view}")
        if key not in self._png_cache:
            img = self.image_array(roi, view).astype(np.float32)
            mask = self._get_mask(roi, view)
            rgb = np.repeat(img[:, :, None], 3, axis=2)
            tint = np.asarray(color, dtype=np.float32)[None, None, :]
            out = rgb.copy()
            out[mask] = (1.0 - alpha) * rgb[mask] + alpha * tint[0, 0]
            buf = io.BytesIO()
            Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG")
            self._png_cache[key] = buf.getvalue()
        return self._png_cache[key]
