"""Stage 2 - feature manifests, populations, preprocessing and redundancy.

Outputs (under cleaned_data/feature_clustering_v1/):
  manifests/        the explicit feature manifests actually used
  preprocessing/    availability, populations, transformation diagnostics,
                    scaler and composition sensitivity, redundancy analysis
  models/           the fitted canonical preprocessors (joblib)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import io, manifests
from vfp.config import OUT, RunConfig, ensure_out, versions
from vfp.preprocess import OCCUPANCY, Preprocessor, PreprocessOptions

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)
N = len(fs.index)
print(f"loaded {N} trajectories")

LOG: list[str] = []


def log(msg: str) -> None:
    print(msg)
    LOG.append(msg)


# ------------------------------------------------------------- 1. manifests
man_rows = []
for level in ("primary", "extended"):
    for combo in manifests.COMBINATIONS:
        specs = manifests.combo_specs(combo, level)
        df = manifests.manifest_frame(specs, f"{level}:{combo}")
        man_rows.append(df)
MAN = pd.concat(man_rows, ignore_index=True)
MAN.to_csv(P("manifests", "feature_manifests.csv"), index=False)
log(f"manifests: {MAN['representation'].nunique()} representations, "
    f"{len(MAN)} rows, {MAN['column'].nunique()} distinct columns")

# F3 detailed-transition variant (sensitivity analysis)
MAN_DET = manifests.manifest_frame(
    manifests.extended("F3", transitions="detailed"), "extended_detailed:F3")
MAN_DET.to_csv(P("manifests", "feature_manifest_F3_detailed_transitions.csv"), index=False)


# ---------------------------------------------- 2. availability & populations
avail_rows = []
for c in sorted(MAN["column"].unique()):
    v = fs.column(c)
    num = np.issubdtype(v.dtype, np.number)
    vv = v.replace([np.inf, -np.inf], np.nan) if num else v
    avail_rows.append({
        "column": c,
        "block": fs.block_of(c),
        "dtype": str(v.dtype),
        "n_available": int(vv.notna().sum()),
        "availability_pct": float(100 * vv.notna().mean()),
        "n_zero": int((vv == 0).sum()) if num else np.nan,
        "n_negative": int((vv < 0).sum()) if num else np.nan,
    })
AV = pd.DataFrame(avail_rows)
AV.to_csv(P("preprocessing", "manifest_column_availability.csv"), index=False)
log("availability: " + ", ".join(
    f"{r.column}={r.availability_pct:.2f}%" for r in
    AV[AV.availability_pct < 100].itertuples()) or "availability: all 100%")

pop_rows, populations = [], {}
for level in ("primary", "extended"):
    for combo in manifests.COMBINATIONS:
        pp = Preprocessor(manifests.combo_specs(combo, level))
        idx = pp.complete_case_index(fs)
        key = f"{level}:{combo}"
        populations[key] = idx
        pop_rows.append({"representation": key, "n_complete_case": len(idx),
                         "pct": 100 * len(idx) / N,
                         "n_excluded": N - len(idx)})
POP = pd.DataFrame(pop_rows)
POP.to_csv(P("preprocessing", "complete_case_populations.csv"), index=False)

IDX_PRIMARY = populations["primary:F1+F2+F3"]
IDX_EXTENDED = populations["extended:F1+F2+F3"]
IDX_MATCHED = IDX_PRIMARY.intersection(IDX_EXTENDED)
for name, idx in [("primary_full", IDX_PRIMARY), ("extended_full", IDX_EXTENDED),
                  ("matched_primary_extended", IDX_MATCHED), ("all_screened", fs.index)]:
    pd.Series(idx, name="track_id").to_frame().to_csv(
        P("preprocessing", f"population_{name}.csv"), index=False)
log(f"populations: primary={len(IDX_PRIMARY)}, extended={len(IDX_EXTENDED)}, "
    f"matched={len(IDX_MATCHED)} of {N}")

# Is the excluded set a biased subsample?  Compare the primary descriptors of
# the trajectories lost when moving from the primary to the extended manifest.
lost = IDX_PRIMARY.difference(IDX_EXTENDED)
comp_rows = []
for c in [s.column for s in manifests.combo_specs("F1+F2+F3", "primary")]:
    v = fs.column(c)
    if not np.issubdtype(v.dtype, np.number):
        a = v.loc[IDX_MATCHED].value_counts(normalize=True)
        b = v.loc[lost].value_counts(normalize=True)
        for lev in sorted(set(a.index) | set(b.index)):
            comp_rows.append({"column": f"{c}={lev}", "matched_value": float(a.get(lev, 0)),
                              "lost_value": float(b.get(lev, 0)), "statistic": "fraction"})
        continue
    v = v.replace([np.inf, -np.inf], np.nan)
    comp_rows.append({"column": c, "matched_value": float(v.loc[IDX_MATCHED].median()),
                      "lost_value": float(v.loc[lost].median()), "statistic": "median"})
LOST = pd.DataFrame(comp_rows)
LOST["n_matched"], LOST["n_lost"] = len(IDX_MATCHED), len(lost)
LOST.to_csv(P("preprocessing", "excluded_population_comparison.csv"), index=False)
log(f"extended manifest loses {len(lost)} trajectories relative to the primary one")


# ------------------------------------------- 3. transformation diagnostics
def shape_stats(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "min": float(x.min()), "median": float(np.median(x)),
            "max": float(x.max()), "skew": float(skew(x)),
            "excess_kurtosis": float(kurtosis(x, fisher=True))}


tr_rows = []
for s in {sp.column: sp for sp in manifests.combo_specs("F1+F2+F3", "extended")}.values():
    if s.role == "categorical":
        continue
    raw = fs.column(s.column).replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    raw = raw[np.isfinite(raw)]
    before = shape_stats(raw)
    st: dict = {}
    from vfp.preprocess import _apply_transform
    after = shape_stats(_apply_transform(raw, s.transform, st))
    tr_rows.append({"column": s.column, "block": s.block, "transform": s.transform,
                    "log_shift": st.get("log_shift", np.nan),
                    **{f"before_{k}": v for k, v in before.items()},
                    **{f"after_{k}": v for k, v in after.items()},
                    "abs_skew_reduction": abs(before["skew"]) - abs(after["skew"])})
TR = pd.DataFrame(tr_rows)
TR.to_csv(P("preprocessing", "transformation_diagnostics.csv"), index=False)
worse = TR[TR.abs_skew_reduction < 0]
log(f"transformations: |skew| reduced for {int((TR.abs_skew_reduction > 0).sum())}/"
    f"{len(TR)} columns; increased for {len(worse)} "
    f"({', '.join(worse.column) if len(worse) else 'none'})")

# Yeo-Johnson alternative, for reference only (not the default: it is a fitted,
# data-dependent transform and is harder to interpret in physical units).
yj_rows = []
for s in {sp.column: sp for sp in manifests.combo_specs("F1+F2+F3", "extended")}.values():
    if s.role == "categorical":
        continue
    raw = fs.column(s.column).replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    raw = raw[np.isfinite(raw)]
    st = {}
    from vfp.preprocess import _apply_transform
    a = shape_stats(_apply_transform(raw, "yeo-johnson", st))
    yj_rows.append({"column": s.column, "lambda": st.get("lambda", np.nan),
                    "yj_skew": a["skew"], "yj_excess_kurtosis": a["excess_kurtosis"]})
pd.DataFrame(yj_rows).to_csv(P("preprocessing", "yeo_johnson_reference.csv"), index=False)


# ----------------------------------------------- 4. compositional treatment
occ = fs.F2[OCCUPANCY]
occ_rows = {
    "n_tracks": len(occ),
    "max_abs_sum_deviation": float((occ.sum(axis=1) - 1).abs().max()),
    "n_with_any_zero": int((occ <= 0).any(axis=1).sum()),
    "pct_with_any_zero": float(100 * (occ <= 0).any(axis=1).mean()),
    "n_single_state": int((occ > 0).sum(axis=1).eq(1).sum()),
    "pct_single_state": float(100 * (occ > 0).sum(axis=1).eq(1).mean()),
    "mean_n_states_present": float((occ > 0).sum(axis=1).mean()),
}
occ_rows.update({f"pct_zero_{s}": float(100 * (occ[s] <= 0).mean()) for s in OCCUPANCY})
with open(P("preprocessing", "composition_structure.json"), "w") as f:
    json.dump(occ_rows, f, indent=2)
log(f"composition: {occ_rows['pct_with_any_zero']:.2f}% of trajectories contain at "
    f"least one structural zero; {occ_rows['pct_single_state']:.2f}% are single-state "
    f"-> log-ratio (ilr) coordinates depend heavily on the zero-replacement constant")

# entropy is a deterministic function of the composition: quantify it
from scipy.stats import entropy as _ent
p = occ.to_numpy(dtype=float)
recomputed = _ent(np.where(p > 0, p, 1e-300), base=np.e, axis=1) / np.log(4)
ent_check = {
    "max_abs_difference_to_saved_entropy":
        float(np.nanmax(np.abs(recomputed - fs.F2["occupancy_entropy"].to_numpy()))),
    "spearman_entropy_vs_max_fraction":
        float(spearmanr(fs.F2["occupancy_entropy"], occ.max(axis=1))[0]),
}
with open(P("preprocessing", "entropy_dependency.json"), "w") as f:
    json.dump(ent_check, f, indent=2)
log(f"occupancy_entropy reproduced from the four fractions to "
    f"{ent_check['max_abs_difference_to_saved_entropy']:.2e}; it carries no "
    f"information beyond the composition")


# ------------------------------------------ 5. preprocessing configurations
CONFIGS = {
    "canonical": PreprocessOptions(composition="hellinger", scaler="standard",
                                   block_weighting=False),
    "canonical_weighted": PreprocessOptions(composition="hellinger", scaler="standard",
                                            block_weighting=True),
    "robust": PreprocessOptions(composition="hellinger", scaler="robust"),
    "composition_raw": PreprocessOptions(composition="raw", scaler="standard"),
    "composition_ilr": PreprocessOptions(composition="ilr", scaler="standard"),
    "no_entropy": PreprocessOptions(composition="hellinger", scaler="standard",
                                    include_entropy=False),
    "untransformed": PreprocessOptions(composition="raw", scaler="standard",
                                       transforms=False),
    "group_weighted": PreprocessOptions(composition="hellinger", scaler="standard",
                                        block_weighting=True, weight_unit="group"),
}

import joblib

cfg_rows = []
for level in ("primary", "extended"):
    idx = IDX_PRIMARY if level == "primary" else IDX_EXTENDED
    for combo in manifests.COMBINATIONS:
        specs = manifests.combo_specs(combo, level)
        for cname, opts in CONFIGS.items():
            pp = Preprocessor(specs, opts)
            Z = pp.fit_transform(fs, idx)
            tag = f"{level}__{combo.replace('+','')}__{cname}"
            Z.to_parquet(P("preprocessing", "matrices", f"{tag}.parquet"))
            joblib.dump(pp, P("models", "preprocessors", f"{tag}.joblib"))
            pp.report().to_csv(P("preprocessing", "reports", f"{tag}.csv"), index=False)
            cfg_rows.append({
                "representation": f"{level}:{combo}", "config": cname, "tag": tag,
                "n_rows": Z.shape[0], "n_columns": Z.shape[1],
                "dropped_constant": ";".join(pp.dropped_constant_),
                "composition": opts.composition, "scaler": opts.scaler,
                "block_weighting": opts.block_weighting,
                "weight_unit": opts.weight_unit if opts.block_weighting else "",
                "include_entropy": opts.include_entropy, "transforms": opts.transforms,
                "max_abs_value": float(np.abs(Z.to_numpy()).max()),
            })
CFG = pd.DataFrame(cfg_rows)
CFG.to_csv(P("preprocessing", "matrix_inventory.csv"), index=False)
log(f"built {len(CFG)} preprocessed matrices "
    f"({CFG.representation.nunique()} representations x {len(CONFIGS)} configurations)")


# --------------------------------------------------- 6. redundancy analysis
def vif_table(Z: pd.DataFrame) -> pd.DataFrame:
    A = Z.to_numpy(dtype=float)
    rows = []
    for j, c in enumerate(Z.columns):
        y = A[:, j]
        Xo = np.delete(A, j, axis=1)
        Xo = np.column_stack([np.ones(len(Xo)), Xo])
        beta, *_ = np.linalg.lstsq(Xo, y, rcond=None)
        resid = y - Xo @ beta
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan
        rows.append({"column": c, "r_squared_on_others": r2,
                     "vif": np.inf if (r2 is not None and r2 >= 1 - 1e-12)
                            else 1.0 / (1.0 - r2)})
    return pd.DataFrame(rows)


for level in ("primary", "extended"):
    idx = IDX_PRIMARY if level == "primary" else IDX_EXTENDED
    specs = manifests.combo_specs("F1+F2+F3", level)
    pp = Preprocessor(specs, CONFIGS["canonical"])
    Z = pp.fit_transform(fs, idx)

    rho = pd.DataFrame(spearmanr(Z.to_numpy()).statistic, index=Z.columns,
                       columns=Z.columns)
    rho.to_csv(P("preprocessing", f"redundancy_spearman_{level}.csv"))
    pear = Z.corr()
    pear.to_csv(P("preprocessing", f"redundancy_pearson_{level}.csv"))

    iu = np.triu_indices_from(rho.to_numpy(), k=1)
    pairs = pd.DataFrame({
        "a": np.asarray(Z.columns)[iu[0]], "b": np.asarray(Z.columns)[iu[1]],
        "spearman": rho.to_numpy()[iu], "pearson": pear.to_numpy()[iu]})
    pairs["abs_spearman"] = pairs.spearman.abs()
    pairs.sort_values("abs_spearman", ascending=False).to_csv(
        P("preprocessing", f"redundancy_pairs_{level}.csv"), index=False)

    v = vif_table(Z)
    v.insert(1, "block", [pp.column_block_[c] for c in v.column])
    v.to_csv(P("preprocessing", f"redundancy_vif_{level}.csv"), index=False)

    ev = np.linalg.eigvalsh(np.cov(Z.to_numpy().T))[::-1]
    cond = float(np.sqrt(ev[0] / ev[-1])) if ev[-1] > 0 else np.inf
    hi = pairs[pairs.abs_spearman >= 0.80]
    log(f"redundancy [{level}]: {len(hi)} pair(s) with |Spearman| >= 0.80"
        + (f" ({'; '.join(f'{r.a}~{r.b}:{r.spearman:+.2f}' for r in hi.itertuples())})"
           if len(hi) else "")
        + f"; max VIF = {v.vif.max():.1f} ({v.loc[v.vif.idxmax(), 'column']})"
        + f"; condition number = {cond:.1f}")

# ---------------------------------------------------------------- 7. log
with open(P("preprocessing", "stage2_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
with open(P("preprocessing", "environment.json"), "w") as f:
    json.dump(versions(), f, indent=2)
print("\nStage 2 complete ->", OUT / "preprocessing")
