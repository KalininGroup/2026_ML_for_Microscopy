"""Phase 2: grouped synthetic VALIDATION only -> deterministic selection -> frozen config.

Reads only split='validation' (9 base scenes, 108 images). Never touches test images.
Refuses to overwrite an existing frozen_config.json.
"""
import hashlib
import importlib.metadata as md
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trust_atoms import core, pipeline as pl, reliability as rel  # noqa: E402

DATA = ROOT / "data/prepared/ladder-30"
OUT = ROOT / "outputs/validation"
CFG = ROOT / "config/frozen_config.json"
if CFG.exists():
    sys.exit(f"{CFG} already exists: configuration is frozen; refusing to re-select.")
T0 = time.time()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

rows, views, det_info = pl.detect_split(DATA, "validation", OUT / "view_predictions.csv")
assert len(rows) == 108 and len({r["group_id"] for r in rows}) == 9
assert all(r["split"] == "validation" for r in rows)
matches = pl.all_matches(views)
scores = pl.all_scores(views, matches)
outputs = pl.method_outputs(views, matches)
conf_dist = pl.confidence_distributions(views, matches)
assert conf_dist["all_finite"] and conf_dist["all_nonnegative"], "per-column confidence invalid"

# Official evaluation of every candidate (+ raw reference). image_confidence placeholder
# = official Gaussian image confidence; selection uses full-set metrics only.
off_g = {k: s["official_gaussian"] for k, s in scores.items()}
off_r = {k: s["official_raw"] for k, s in scores.items()}
table, per_image = {}, {}
for name in [c["name"] for c in core.CANDIDATES] + ["raw"]:
    table[name], per_image[name] = pl.score_method(
        DATA, "validation", rows, outputs[name], off_r if name == "raw" else off_g, OUT / "methods" / name)

# Merge genuinely identical policies (identical fused coordinates on all 108 images).
cand_names = [c["name"] for c in core.CANDIDATES]
groups = core.merge_identical({n: {k: outputs[n][k][0] for k in outputs[n]} for n in cand_names})
simp = {c["name"]: c["simplicity"] for c in core.CANDIDATES}
reps = [min(g, key=lambda n: simp[n]) for g in groups]
selected, trace = core.select_candidate(
    [{"name": n, "simplicity": simp[n], "f1": table[n]["f1"], "mean_error_px": table[n]["mean_error_px"]} for n in reps])
trace["identical_policy_groups"] = groups
trace["representatives"] = reps

# Technical regression vs published starter validation baselines (rounded to 4 dp).
published = {"raw": (0.8075, 0.7532), "gaussian_only": (0.9797, 0.4727)}
pub_check = {n: {"published_f1": f, "published_err": e, "f1": round(table[n]["f1"], 4),
                 "err": round(table[n]["mean_error_px"], 4),
                 "match": round(table[n]["f1"], 4) == f and round(table[n]["mean_error_px"], 4) == e}
             for n, (f, e) in published.items()}

# Supplementary validation reliability for the selected method (no decision uses this).
sel_rows = per_image[selected]
score_maps = {s: {k: scores[k][s] for k in scores} for s in rel.SCORES}
val_rel = {s: {"curve": rel.curve_with_scores(sel_rows, m), "ties": rel.tie_stats(m),
               "spearman_f1": rel.spearman_grouped(sel_rows, m, "f1"),
               "spearman_error": rel.spearman_grouped(sel_rows, m, "mean_error_px")}
           for s, m in score_maps.items()}
val_rel["random"] = {"curve": rel.random_ranking_curve(sel_rows)}

pl.dump(OUT / "validation_results.json", {
    "detection": det_info, "candidates_table": table, "selection_trace": trace,
    "published_baseline_check": pub_check, "confidence_distributions": conf_dist,
    "nn_diagnostic": {n: pl.nn_diagnostic(outputs[n]) for n in cand_names},
    "reliability_selected_method": val_rel,
    "cross_view_pooled": {k: int(sum(s[k] for s in scores.values())) for k in
                          ("n_raw", "n_gaussian", "n_matched", "n_raw_only", "n_gaussian_only")}})
core.write_csv(OUT / "image_scores.csv", [{"image_id": k, **s} for k, s in scores.items()])

if not all(v["match"] for v in pub_check.values()):
    print(json.dumps(pub_check, indent=2))
    sys.exit("STOP: validation baselines do not reproduce published values; not freezing.")

pkgs = {p: md.version(p) for p in ("numpy", "scipy", "pandas", "matplotlib")}
commit = subprocess.check_output(["git", "-C", str(ROOT / "starter"), "rev-parse", "HEAD"], text=True).strip()
integrity = json.loads((ROOT / "logs/dataset_integrity.json").read_text())
selected_def = next(c for c in core.CANDIDATES if c["name"] == selected)
config = {
    "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "selected_method": selected_def,
    "selection_rule": {"metric": "pooled F1 on grouped synthetic validation",
                       "f1_tolerance": core.F1_TOLERANCE,
                       "tie_break": "lowest pooled mean matched error; errors within "
                                    f"{core.ERROR_TIE_TOLERANCE_PX} px tied -> simplest",
                       "undefined_error": "treated as +inf",
                       "trace": trace},
    "candidates": core.CANDIDATES,
    "detector": {**core.DETECTOR, "views_sigma_px": core.VIEWS, "normalization": "percentile 1-99",
                 "max_filter": "9x9", "centroid": "5x5, weights patch-min", "source": "starter baseline.predict"},
    "fusion": {"matching": "official match_coordinates (max cardinality, then min total distance), raw first",
               "radius_px": core.FUSION_RADIUS, "matched_coordinate": "gaussian"},
    "confidence": {"tau_px": core.TAU, "scores": rel.SCORES,
                   "primary_hypothesis": "combined", "comparators": ["official_gaussian", "official_raw", "agreement", "random"],
                   "random_baseline": {"n_permutations": 1000, "seed": 20261217},
                   "tie_break_sensitivity": {"n": 1000, "seed": 20261216},
                   "column_stability": "exp(-d/tau); visual 'stable' if d <= tau"},
    "evaluation": {"gt_tolerance_px": pl.GT_TOLERANCE, "failure": "image F1 < 0.8",
                   "official_coverages": list(rel.OFFICIAL_FRACTIONS), "fine_coverages": list(rel.FINE_FRACTIONS),
                   "bootstrap": {"unit": "base scene (group_id)", "n_boot": 2000,
                                 "seeds": {"spearman": 20261218, "pooled": 20261219}}},
    "data": {"ladder_manifest_sha256": integrity["ladder-30"]["manifest_sha256"],
             "experimental_manifest_sha256": integrity["experimental"]["manifest_sha256"],
             "validation_groups": integrity["ladder-30"]["validation_groups"],
             "test_groups": integrity["ladder-30"]["test_groups"],
             "source_md5": {"experimental_test_set.pkl": "56bed6de4121b6af80567d7b856a6c83",
                            "simulated_SSIM_test_set.pkl": "5ead6d36c9a12de27d9cc72bd96057a6"}},
    "source_version": {"starter_repo": "https://github.com/DL4EM/michack3-trustworthy-atoms",
                       "starter_commit": commit},
    "method_code_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in [
        ROOT / "src/trust_atoms/core.py", ROOT / "starter/src/atoms_challenge/baseline.py",
        ROOT / "starter/src/atoms_challenge/metrics.py", ROOT / "starter/src/atoms_challenge/run.py",
        ROOT / "starter/src/atoms_challenge/data.py"]},
    "support_code_sha256_informational": {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in [
        ROOT / "src/trust_atoms/pipeline.py", ROOT / "src/trust_atoms/reliability.py", Path(__file__)]},
    "environment": {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), **pkgs},
    "validation_summary": {n: {k: table[n][k] for k in ("tp", "fp", "fn", "precision", "recall", "f1",
                                                        "mean_error_px", "median_error_px", "n_failures")}
                           for n in table},
}
CFG.parent.mkdir(parents=True, exist_ok=True)
CFG.write_text(json.dumps(config, indent=2) + "\n")
digest = sha(CFG)
(CFG.parent / "frozen_config.sha256").write_text(f"{digest}  frozen_config.json\n")
runtime = round(time.time() - T0, 2)
pl.dump(ROOT / "logs/validation_freeze.json", {"selected": selected, "config_sha256": digest,
                                               "runtime_s": runtime, "detection": det_info})
print(json.dumps({"selected": selected, "trace": trace, "published_check": pub_check,
                  "table": {n: {k: table[n][k] for k in ("tp", "fp", "fn", "f1", "mean_error_px", "median_error_px", "n_failures")}
                            for n in table}, "config_sha256": digest, "runtime_s": runtime}, indent=2))
