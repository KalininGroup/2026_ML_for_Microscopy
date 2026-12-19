"""Reproducible local dataset and baseline audit for Challenge 3.19.

This script checks local files only. It does not download data, train models or tune anything.
Run from the project root:

    python scripts/audit_local.py

It writes docs/audit-evidence.json and exits non-zero if a check fails.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VIEWS = ("bse_low", "bse_high", "se_low", "se_high")

# Values documented in docs/baseline-results.md, rounded as printed there.
DOCUMENTED_MAE_PP = {
    "public": {
        "training_mean": 14.26,
        "always_low": 20.06,
        "always_high": 20.97,
        "random_upgrade": 19.48,
        "quality_gate": 22.35,
        "quality_gate_abstain": 50.90,
    },
    "public_otsu": {
        "training_mean": 14.26,
        "always_low": 15.67,
        "always_high": 14.41,
        "random_upgrade": 14.43,
        "quality_gate": 15.09,
        "quality_gate_abstain": 35.33,
    },
}
DOCUMENTED_ABSTAIN_COVERAGE = {
    "public": 1.0 / 12.0,
    "public_otsu": 4.0 / 12.0,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_raw() -> dict:
    raw = ROOT / "data" / "raw"
    checksums = json.loads((raw / "checksums.json").read_text(encoding="utf-8"))
    matched, mismatched, missing = [], [], []
    extensions = Counter()
    for rel, meta in sorted(checksums.items()):
        path = raw / rel
        extensions[Path(rel).suffix.lower()] += 1
        if not path.exists():
            missing.append(rel)
            continue
        actual = sha256_file(path)
        if actual == meta["sha256"]:
            matched.append(rel)
        else:
            mismatched.append({"file": rel, "expected": meta["sha256"], "actual": actual})
    raw_files = [p for p in raw.rglob("*") if p.is_file()]
    return {
        "checksum_entries": len(checksums),
        "sha256_matched": len(matched),
        "sha256_mismatched": mismatched,
        "missing": missing,
        "raw_files_total_including_checksums_json": len(raw_files),
        "payload_extensions": dict(sorted(extensions.items())),
        "ok": len(matched) == len(checksums) and not mismatched and not missing,
    }


def audit_processed() -> dict:
    processed = ROOT / "data" / "processed"
    index = json.loads((processed / "index.json").read_text(encoding="utf-8"))
    regions = index["regions"]
    specimens = Counter(region["specimen"] for region in regions)
    view_counts = Counter()
    dwell_by_view: dict[str, set[float]] = {view: set() for view in VIEWS}
    crop_hw = set()
    image_shapes, label_shapes, label_dtypes, label_values = set(), set(), set(), set()
    image_files, label_files, missing_files = 0, 0, []
    for region in regions:
        crop_hw.add(tuple(region["crop_yxhw"][2:]))
        roi = region["roi"]
        for view in VIEWS:
            spec = region["views"].get(view)
            if spec is None:
                missing_files.append(f"{roi}:{view}:index")
                continue
            view_counts[view] += 1
            dwell_by_view[view].add(float(spec["dwell_s"]))
            path = processed / "images" / f"{roi}__{view}.npy"
            if not path.exists():
                missing_files.append(str(path.relative_to(ROOT)))
                continue
            image = np.load(path, mmap_mode="r")
            image_shapes.add(str(image.shape))
            image_files += 1
        label_path = processed / "labels" / f"{roi}.npy"
        if not label_path.exists():
            missing_files.append(str(label_path.relative_to(ROOT)))
            continue
        label = np.load(label_path, mmap_mode="r")
        label_shapes.add(str(label.shape))
        label_dtypes.add(str(label.dtype))
        label_values.update(int(v) for v in np.unique(label))
        label_files += 1
    dwell_summary = {}
    for view in VIEWS:
        vals = sorted(dwell_by_view[view])
        dwell_summary[view] = [v if v != 1e-10 else round(v, 10) for v in vals]
    return {
        "n_regions": len(regions),
        "regions_per_specimen": dict(sorted(specimens.items())),
        "n_specimens": len(specimens),
        "views_per_region": dict(sorted(view_counts.items())),
        "dwell_seconds_by_view": dwell_summary,
        "crop_hw": sorted(list(crop_hw)),
        "processed_image_files": image_files,
        "processed_label_files": label_files,
        "image_shapes": sorted(image_shapes),
        "label_shapes": sorted(label_shapes),
        "label_dtypes": sorted(label_dtypes),
        "label_values": sorted(label_values),
        "missing_files": missing_files,
        "ok": len(regions) == 12
        and image_files == 48
        and label_files == 12
        and not missing_files,
    }


def audit_baselines() -> dict:
    result = {"methods": {}, "ok": True}
    for name in ("public", "public_otsu"):
        summary_path = ROOT / "results" / name / "summary.json"
        if not summary_path.exists():
            result["methods"][name] = {"present": False}
            result["ok"] = False
            continue
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        policies = {}
        checks = {}
        for policy in DOCUMENTED_MAE_PP[name]:
            raw = data["policies"][policy]
            policies[policy] = {
                "mae_pp": round(raw["mae_pp"], 4),
                "coverage": round(raw["coverage"], 4),
                "wrong_stop_fraction_of_all": round(raw["wrong_stop_fraction_of_all"], 4),
                "wrong_stop_fraction_of_accepted": round(raw["wrong_stop_fraction_of_accepted"], 4),
                "cost_proxy": round(raw["cost_proxy"], 1),
                "iou": None if raw.get("iou") is None else round(raw["iou"], 4),
                "n_rois": raw["n_rois"],
            }
            expected = DOCUMENTED_MAE_PP[name][policy]
            checks[policy] = bool(abs(round(raw["mae_pp"], 2) - expected) < 1e-9)
            if policy == "quality_gate_abstain":
                checks["quality_gate_abstain_coverage"] = bool(
                    abs(raw["coverage"] - DOCUMENTED_ABSTAIN_COVERAGE[name]) < 1e-4
                )
        method_ok = all(checks.values())
        result["ok"] = result["ok"] and method_ok
        result["methods"][name] = {
            "present": True,
            "method": data["method"],
            "upgrade_fraction": data["upgrade_fraction"],
            "tolerance_pp": data["tolerance_pp"],
            "seed": data["seed"],
            "cost_units": data["cost_units"],
            "policies": policies,
            "matches_docs_baseline_results": method_ok,
            "documented_value_checks": checks,
        }
    return result


def audit_diagnostics() -> dict:
    path = ROOT / "results" / "diagnostics" / "summary.json"
    if not path.exists():
        return {"present": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {
        "present": True,
        "scope": "exploratory evaluator-only diagnostic with specimen-held-out predictions",
        "uses_held_out_labels": True,
        "must_not_be_used_for_policy_or_feature_selection": True,
        "methods": {},
    }
    for method in ("fitted", "otsu"):
        m = data[method]
        per_view = {}
        for view in VIEWS:
            v = m[view]
            per_view[view] = {
                "mae_pp": round(v["mae_pp"], 3),
                "bias_pp": round(v["bias_pp"], 3),
                "mean_iou": round(v["mean_iou"], 3),
                "within_5pp": v["within_5pp"],
            }
        out["methods"][method] = {
            "per_view": per_view,
            "oracle_mean_best_pp": round(m["oracle_mean_best_pp"], 3),
            "oracle_within_5pp": m["oracle_within_5pp"],
        }
    return out


def main() -> int:
    evidence = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": "3.19 Know when to stop",
        "root": "G:/michack3-work",
        "python": platform.python_version(),
        "raw": audit_raw(),
        "processed": audit_processed(),
        "baselines": audit_baselines(),
        "diagnostics": audit_diagnostics(),
    }
    out = ROOT / "docs" / "audit-evidence.json"
    out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ok = evidence["raw"]["ok"] and evidence["processed"]["ok"] and evidence["baselines"]["ok"]
    print(f"raw checksums: {evidence['raw']['sha256_matched']}/{evidence['raw']['checksum_entries']} matched")
    print(f"processed: images={evidence['processed']['processed_image_files']} labels={evidence['processed']['processed_label_files']} regions={evidence['processed']['n_regions']}")
    print(f"baselines match docs: {evidence['baselines']['ok']}")
    print(f"wrote {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
