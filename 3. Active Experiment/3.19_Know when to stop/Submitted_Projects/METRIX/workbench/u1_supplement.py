"""Read-only SUPPLEMENTARY reader for the METRIX-U1 retrospective uncertainty report.

METRIX-U1 is NOT the primary method.  Frozen METRIX v1 (policy ``METRIX_adaptive``) remains the
primary method and decision policy of the workbench.  This module only reads the precomputed,
retrospective U1 outer run in ``claude_u1/results`` (outer test exposed before freeze), records
the SHA-256 of every file it reads, compares it with ``claude_u1/handoff_manifest.json`` and
serves the values unchanged.  It never imports the engine, never recomputes U1 and never feeds
anything back into the v1 replay.

Observation vs evaluation separation mirrors the v1 workbench: the per-ROI payload carries no
reference / error / inclusion fields unless ``include_evaluation`` is explicitly requested (and the
evaluation layer is enabled); those fields are always flagged retrospective.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

WORKBENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = WORKBENCH_DIR.parent
DEFAULT_U1_DIR = REPO_ROOT / "claude_u1" / "results"
DEFAULT_MANIFEST = REPO_ROOT / "claude_u1" / "handoff_manifest.json"

TRACES = "u1_decision_traces.csv"
SUMMARY = "u1_summary.json"
COMPARISON = "u1_comparison.csv"
IDENTIFIABILITY = "u1_identifiability.json"
VOI = "u1_voi_retrospective.csv"
REQUIRED_FILES = (TRACES, SUMMARY, COMPARISON, IDENTIFIABILITY, VOI)

PRIMARY_TAU_PP = 5.0

# Evaluation-only columns of u1_decision_traces.csv (never in the observation payload).
EVALUATION_FIELDS = (
    "reference_fraction",
    "error_pp",
    "signed_error_pp",
    "wrong_stop",
    "wrong_stop_5pp",
    "u1_interval_includes_truth",
    "meas_interval_includes_truth",
)
FLOAT_FIELDS = (
    "tau_pp", "estimate", "bse_fraction", "se_cal_fraction", "u_sens_pp", "u_det_pp", "u_meas_pp",
    "bias_envelope_pp", "half_width_pp", "interval_lo", "interval_hi", "meas_interval_lo",
    "meas_interval_hi", "mask_disagreement_D", "cost_proxy", "reference_fraction", "error_pp",
    "signed_error_pp",
)
INT_FIELDS = ("n_acquisitions",)
BOOL_FIELDS = ("accepted", "wrong_stop", "wrong_stop_5pp", "u1_interval_includes_truth", "meas_interval_includes_truth")

# Plain-language glosses for U1 reason codes (codes are displayed verbatim as codes only).
REASON_GLOSS = {
    "certified_stage1": "envelope within tolerance (heuristic) at stage 1 (BSE-low + SE-low)",
    "certified_stage2": "envelope within tolerance (heuristic) at stage 2 (BSE-high + SE-low)",
    "shared_bias_envelope_exceeds_tolerance": "training-observed shared-bias envelope exceeds the tolerance",
    "measurement_sensitivity_exceeds_tolerance": "image-only measurement sensitivity exceeds the tolerance",
}

DISCLOSURE = {
    "role": "SUPPLEMENTARY — not the primary decision",
    "primary": "Frozen METRIX v1 (policy METRIX_adaptive, otsu, T = 0.70) is the primary method and decision policy.",
    "provenance": (
        "U1 values are read unchanged from a precomputed retrospective run of METRIX-U1 "
        "(claude_u1/results; outer test exposed before freeze). They are not recomputed by the workbench "
        "and never change the v1 replay decision."
    ),
    "range_semantics": (
        "Non-probabilistic sensitivity + training-observed bias envelope — NOT a confidence interval, "
        "NOT a calibrated guarantee."
    ),
    "shared_bias": "NON-IDENTIFIABLE from acquired views",
    "zero_coverage_note": (
        "0 wrong stops at 0 coverage is not superior performance; U1 declines to accept any ROI because "
        "training-observed shared bias ({b_lo:.1f}–{b_hi:.1f} pp) exceeds the {tau:g} pp tolerance."
    ),
}


class U1Unavailable(RuntimeError):
    """Raised when the U1 supplementary files are missing or unreadable (explicit error state)."""


def resolve_u1_dir(u1_dir: str | os.PathLike | None = None) -> Path:
    return Path(u1_dir or os.environ.get("METRIX_U1_DIR") or DEFAULT_U1_DIR)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_float(v: str) -> float | None:
    if v is None or str(v).strip() == "":
        return None
    return float(v)


def _to_bool(v: str) -> bool | None:
    if v is None or str(v).strip() == "":
        return None
    s = str(v).strip().lower()
    if s in ("true", "1"):
        return True
    if s in ("false", "0"):
        return False
    raise ValueError(f"not a boolean: {v!r}")


def _typed_row(raw: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k in FLOAT_FIELDS:
            out[k] = _to_float(v)
        elif k in INT_FIELDS:
            out[k] = int(v) if str(v).strip() else None
        elif k in BOOL_FIELDS:
            out[k] = _to_bool(v)
        else:
            out[k] = v
    return out


def _tau_key(tau: float) -> str:
    return f"{float(tau):g}"


class U1Supplement:
    """Loads the U1 files once (re-checked on every call via file stats) and serves public payloads."""

    def __init__(self, u1_dir: str | os.PathLike | None = None, manifest_path: str | os.PathLike | None = None):
        self.dir = resolve_u1_dir(u1_dir)
        self.manifest_path = Path(manifest_path) if manifest_path else self.dir.parent / "handoff_manifest.json"
        self._cache: dict[str, Any] | None = None
        self._stamp: tuple | None = None

    # ------------------------------------------------------------------ loading

    def _stat_stamp(self) -> tuple:
        stamp = []
        for name in REQUIRED_FILES:
            p = self.dir / name
            if not p.exists():
                raise U1Unavailable(
                    f"METRIX-U1 supplementary file not found: {p}. The supplementary U1 panel is unavailable; "
                    "frozen METRIX v1 (primary) is unaffected."
                )
            st = p.stat()
            stamp.append((name, st.st_size, st.st_mtime_ns))
        return tuple(stamp)

    def load(self) -> dict[str, Any]:
        stamp = self._stat_stamp()
        if self._cache is not None and stamp == self._stamp:
            return self._cache
        try:
            data = self._load_uncached()
        except U1Unavailable:
            raise
        except Exception as exc:
            raise U1Unavailable(f"METRIX-U1 supplementary files could not be read: {type(exc).__name__}: {exc}") from exc
        self._cache, self._stamp = data, stamp
        return data

    def _load_uncached(self) -> dict[str, Any]:
        files = {}
        manifest_sha: dict[str, str] = {}
        manifest_error = None
        if self.manifest_path.exists():
            try:
                manifest_sha = json.loads(self.manifest_path.read_text(encoding="utf-8")).get("sha256", {}) or {}
            except Exception as exc:  # pragma: no cover - defensive
                manifest_error = f"{type(exc).__name__}: {exc}"
        else:
            manifest_error = f"manifest not found: {self.manifest_path}"
        for name in REQUIRED_FILES:
            p = self.dir / name
            sha = _sha256(p)
            expected = manifest_sha.get(name)
            files[name] = {
                "path": str(p),
                "sha256": sha,
                "manifest_sha256": expected,
                "matches_manifest": (sha == expected) if expected else None,
                "bytes": p.stat().st_size,
            }
        with (self.dir / TRACES).open(newline="", encoding="utf-8") as fh:
            raw_rows = list(csv.DictReader(fh))
        if not raw_rows:
            raise U1Unavailable(f"{TRACES} contains no rows")
        missing_cols = [c for c in ("roi", "tau_pp", "action", "reason", "estimate", "half_width_pp") if c not in raw_rows[0]]
        if missing_cols:
            raise U1Unavailable(f"{TRACES} lacks required columns: {', '.join(missing_cols)}")
        rows = [_typed_row(r) for r in raw_rows]
        with (self.dir / COMPARISON).open(newline="", encoding="utf-8") as fh:
            comparison = []
            for r in csv.DictReader(fh):
                row: dict[str, Any] = {}
                for k, v in r.items():
                    if k in ("policy", "semantics"):
                        row[k] = v
                    else:
                        row[k] = _to_float(v)
                row["semantics_display"] = _plain(row.get("semantics", ""))
                row["is_u1"] = str(row.get("policy", "")).startswith("METRIX-U1") or "U1 component" in str(row.get("policy", ""))
                row["policy_display"] = _plain(row.get("policy", ""))
                comparison.append(row)
        summary = json.loads((self.dir / SUMMARY).read_text(encoding="utf-8"))
        identifiability = json.loads((self.dir / IDENTIFIABILITY).read_text(encoding="utf-8"))
        rois = sorted({r["roi"] for r in rows})
        taus = sorted({float(r["tau_pp"]) for r in rows})
        by_key = {(r["roi"], _tau_key(r["tau_pp"])): r for r in rows}
        return {
            "files": files,
            "manifest_path": str(self.manifest_path),
            "manifest_error": manifest_error,
            "rows": rows,
            "by_key": by_key,
            "rois": rois,
            "taus": taus,
            "comparison": comparison,
            "summary": summary,
            "identifiability": identifiability,
        }

    # ------------------------------------------------------------------ public payloads

    def public_row(self, row: dict[str, Any], include_evaluation: bool) -> dict[str, Any]:
        requested = [v for v in str(row.get("requested", "")).split(";") if v]
        out = {k: v for k, v in row.items() if k not in EVALUATION_FIELDS}
        out["reason_code"] = row.get("reason")
        out["reason_gloss"] = REASON_GLOSS.get(str(row.get("reason")), "")
        out["estimate_percent"] = None if row.get("estimate") is None else 100.0 * row["estimate"]
        out["B_train_pp"] = row.get("bias_envelope_pp")
        out["requested_views"] = requested
        out["access_log_entries"] = [e for e in str(row.get("access_log", "")).split(";") if e]
        out["trace_steps"] = [s.strip() for s in str(row.get("trace", "")).split("|") if s.strip()]
        out["bse_high_acquired_by_u1"] = "bse_high" in requested
        out["shared_bias_identifiability"] = "NON-IDENTIFIABLE from acquired views"
        out["sensitivity_range"] = {
            "lo": row.get("meas_interval_lo"),
            "hi": row.get("meas_interval_hi"),
            "definition": "f ± u_meas (image-only sensitivity, clipped to [0, 1])",
        }
        out["envelope_range"] = {
            "lo": row.get("interval_lo"),
            "hi": row.get("interval_hi"),
            "definition": "f ± (B_train + u_meas) (training-observed bias envelope + sensitivity, clipped to [0, 1])",
        }
        out["range_semantics"] = DISCLOSURE["range_semantics"]
        out["evaluation_included"] = bool(include_evaluation)
        if include_evaluation:
            out["evaluation"] = {
                "retrospective": True,
                "note": (
                    "Evaluation-only, retrospective: computed against the starter reference annotation after the "
                    "outer test had been exposed. Never used by U1 or by frozen METRIX v1 to decide."
                ),
                **{k: row.get(k) for k in EVALUATION_FIELDS},
            }
        return out

    def roi_payload(self, roi: str, tau: float | None, include_evaluation: bool) -> dict[str, Any]:
        data = self.load()
        if roi not in data["rois"]:
            raise KeyError(roi)
        taus = data["taus"]
        tau_list = taus if tau is None else [float(tau)]
        rows = []
        for t in tau_list:
            r = data["by_key"].get((roi, _tau_key(t)))
            if r is None:
                raise LookupError(f"tau_pp={t:g} not present in {TRACES} (available: {', '.join(f'{x:g}' for x in taus)})")
            rows.append(self.public_row(r, include_evaluation))
        payload = {
            "supplementary": True,
            "method": "METRIX-U1",
            "roi": roi,
            "tau_pp": None if tau is None else float(tau),
            "available_taus_pp": taus,
            "disclosure": DISCLOSURE["primary"] + " " + DISCLOSURE["provenance"],
            "range_semantics": DISCLOSURE["range_semantics"],
            "evaluation_included": bool(include_evaluation),
        }
        if tau is None:
            payload["rows"] = rows
        else:
            payload["row"] = rows[0]
        if include_evaluation:
            payload["evaluation_note"] = "Evaluation fields are retrospective (outer test exposed before freeze) and evaluation-only."
        return payload

    def rows_payload(self, tau: float | None, include_evaluation: bool) -> dict[str, Any]:
        data = self.load()
        rows = data["rows"]
        if tau is not None:
            if float(tau) not in data["taus"]:
                raise LookupError(f"tau_pp={float(tau):g} not present in {TRACES}")
            rows = [r for r in rows if float(r["tau_pp"]) == float(tau)]
        out = {
            "supplementary": True,
            "method": "METRIX-U1",
            "tau_pp": None if tau is None else float(tau),
            "available_taus_pp": data["taus"],
            "rois": data["rois"],
            "n_rows": len(rows),
            "rows": [self.public_row(r, include_evaluation) for r in rows],
            "evaluation_included": bool(include_evaluation),
            "range_semantics": DISCLOSURE["range_semantics"],
        }
        if include_evaluation:
            out["evaluation_note"] = "Evaluation fields are retrospective (outer test exposed before freeze) and evaluation-only."
        return out

    def meta_payload(self, include_evaluation: bool = False) -> dict[str, Any]:
        data = self.load()
        comparison = []
        for c in data["comparison"]:
            c = dict(c)
            if not include_evaluation:
                c.pop("interval_inclusion", None)  # reference-based column: evaluation-only
            comparison.append(c)
        summ = data["summary"]
        folds = summ.get("folds", [])
        b_stage1 = {f.get("held_out"): (f.get("bias_envelope_pp") or {}).get("stage1") for f in folds}
        b_vals = [v for v in b_stage1.values() if v is not None]
        if not b_vals:  # fall back to the traces CSV
            b_vals = sorted({r["bias_envelope_pp"] for r in data["rows"] if r.get("stage") == "stage1"})
        b_lo, b_hi = (min(b_vals), max(b_vals)) if b_vals else (float("nan"), float("nan"))
        prim = [r for r in data["rows"] if float(r["tau_pp"]) == PRIMARY_TAU_PP]
        n_acc = sum(1 for r in prim if r.get("accepted"))
        # wrong stops among accepted ROIs; at zero coverage this is 0 by construction
        wrong = sum(1 for r in prim if r.get("accepted") and r.get("wrong_stop_5pp"))
        per_tau = []
        for t in data["taus"]:
            rr = [r for r in data["rows"] if float(r["tau_pp"]) == t]
            per_tau.append({
                "tau_pp": t,
                "n_rois": len(rr),
                "n_accept": sum(1 for r in rr if r.get("action") == "ACCEPT"),
                "n_abstain": sum(1 for r in rr if r.get("action") == "ABSTAIN"),
                "n_bse_high_acquired": sum(1 for r in rr if "bse_high" in str(r.get("requested", "")).split(";")),
            })
        return {
            "available": True,
            "supplementary": True,
            "method": summ.get("method", "METRIX-U1"),
            "version": summ.get("version"),
            "status": summ.get("status"),
            "u1_dir": str(self.dir),
            "manifest_path": data["manifest_path"],
            "manifest_error": data["manifest_error"],
            "files": data["files"],
            "all_files_match_manifest": all(f["matches_manifest"] is True for f in data["files"].values()),
            "disclosure": {k: v for k, v in DISCLOSURE.items() if k != "zero_coverage_note"},
            "rois": data["rois"],
            "available_taus_pp": data["taus"],
            "primary_tau_pp": PRIMARY_TAU_PP,
            "B_train_stage1_pp_by_held_out": b_stage1,
            "per_tau_actions": per_tau,
            "summary_tau5": {
                "tau_pp": PRIMARY_TAU_PP,
                "n_rois": len(prim),
                "n_accepted": n_acc,
                "coverage": (n_acc / len(prim)) if prim else None,
                "wrong_stops_5pp": wrong,
                "retrospective": True,
                "note": DISCLOSURE["zero_coverage_note"].format(b_lo=b_lo, b_hi=b_hi, tau=PRIMARY_TAU_PP)
                if n_acc == 0 else "Coverage and wrong stops are retrospective (outer test exposed before freeze).",
                "B_train_range_pp": [b_lo, b_hi],
            },
            "comparison": comparison,
            "evaluation_included": bool(include_evaluation),
            "comparison_note": (
                "Retrospective comparison from claude_u1/results/u1_comparison.csv (outer test exposed before freeze). "
                "Coverages differ across rows; accepted-only MAE is not comparable at face value. "
                "Frozen METRIX v1 remains the primary decision policy."
            ),
        }


def _plain(text: str) -> str:
    """Replace U1 wording that could read as a formal guarantee by a plain-language gloss (display only)."""
    s = str(text or "")
    s = s.replace("accept = certified within tau under training bias envelope",
                  "accept = envelope within tolerance (heuristic) under training-observed bias envelope")
    s = s.replace("certified", "envelope within tolerance (heuristic)")
    return s
