"""Task 1 - multi-condition biological prevalence fingerprints.

For every cluster of every model, in every evaluation population, we build the
vector of prevalence across all biological conditions *simultaneously*, rather
than a set of pairwise contrasts.

Three weightings are produced and kept separate:

  equal_well        mean over wells of the within-well prevalence  (PRIMARY)
  equal_movie       mean over movies of the within-movie prevalence
  trajectory        pooled count / pooled denominator

For multi-state models two prevalence types are produced:

  conditional       share of the multi-state trajectories (the model's own
                    population) that fall in the cluster
  unconditional     share of ALL trajectories of the parent population

Counts, denominators and the individual well and movie prevalences are all
retained; nothing is reduced to a single number at this stage.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (CONDITION_LABEL, FAMILIES, GROUP_VAR_DEFAULT, NOISE,
                     NOISE_LABELS, POPULATIONS)

_SETTING_OF_RATE = {19.9: "S20", 20.0: "S20", 23.8: "S24", 23.9: "S24",
                    33.1: "S33", 49.8: "S50"}
_ACQ_TABLE = (Path(r"C:\PROJECT_ROOT\cleaned_data")
              / "day_effect_investigation_wuhan_v1" / "tables"
              / "t8_movie_acquisition_all.csv")


def load_meta(family: str) -> pd.DataFrame:
    """Trajectory metadata for one model family, with `setting` attached."""
    base = FAMILIES[family]
    m = pd.read_parquet(base / "features" / "trajectory_metadata.parquet")
    if "setting" not in m.columns:
        A = pd.read_csv(_ACQ_TABLE)
        A["setting"] = (A.frame_interval_nominal_ms.map(_SETTING_OF_RATE)
                        .fillna("unknown"))
        m = m.join(A.set_index("movie_id")[["setting"]], on="movie_id")
        m["setting"] = m.setting.fillna("unknown")
    m["condition_label"] = m.condition.map(CONDITION_LABEL).fillna(m.condition)
    return m


def population_mask(meta: pd.DataFrame, pop_key: str) -> pd.Series:
    """Boolean mask selecting the trajectories of one evaluation population."""
    spec = POPULATIONS[pop_key]
    keep = pd.Series(True, index=meta.index)
    for col, val in spec["filters"].items():
        if col not in meta.columns:
            return pd.Series(False, index=meta.index)
        vals = val if isinstance(val, (list, tuple, set)) else [val]
        keep &= meta[col].isin(vals)
    return keep


def group_variable(pop_key: str) -> str:
    return POPULATIONS[pop_key].get("group_by", GROUP_VAR_DEFAULT)


def population_design(meta: pd.DataFrame, pop_key: str) -> pd.DataFrame:
    """Per-movie design table for one population: well, group, counts."""
    gv = group_variable(pop_key)
    sub = meta[population_mask(meta, pop_key)]
    if sub.empty:
        return pd.DataFrame(columns=["movie_id", "well_id", "group",
                                     "session", "n_parent", "n_multistate"])
    lab = (sub[gv].map(CONDITION_LABEL).fillna(sub[gv])
           if gv == "condition" else sub[gv].astype(str))
    d = pd.DataFrame({"movie_id": sub.movie_id, "well_id": sub.well_id,
                      "group": lab, "session": sub.session,
                      "is_multistate": sub.get("is_multistate", False)})
    out = d.groupby("movie_id").agg(
        well_id=("well_id", "first"), group=("group", "first"),
        session=("session", "first"), n_parent=("well_id", "size"),
        n_multistate=("is_multistate", "sum")).reset_index()
    return out


# ------------------------------------------------------------------- models
def model_inventory() -> pd.DataFrame:
    """Every saved model of both families, with its label-file path."""
    rows = []
    for fam, base in FAMILIES.items():
        for sub, analysis in (("clustering/labels", "global"),
                              ("multistate/labels", "multi_state")):
            d = base.joinpath(*sub.split("/"))
            if not d.exists():
                continue
            for p in sorted(d.glob("*.parquet")):
                mid = p.stem
                rows.append({"family": fam, "analysis": analysis,
                             "model_id": mid, "labels_path": str(p),
                             **_parse_model_id(mid)})
    return pd.DataFrame(rows)


def _parse_model_id(model_id: str) -> dict:
    """Split `F1+F2__kmeans__k4` / `ms__T__gmm__k8` / `F1__hdbscan__mcs299_ms25`."""
    parts = model_id.split("__")
    if parts and parts[0] == "ms":
        parts = parts[1:]
    rep = parts[0] if parts else ""
    alg = parts[1] if len(parts) > 1 else ""
    tail = parts[2] if len(parts) > 2 else ""
    k = np.nan
    if tail.startswith("k") and tail[1:].isdigit():
        k = int(tail[1:])
    return {"representation": rep, "algorithm": alg, "param_tail": tail, "k": k}


def load_labels(labels_path: str) -> pd.Series:
    s = pd.read_parquet(labels_path)["cluster"]
    return s.astype(str)


# -------------------------------------------------------------- fingerprints
def _movie_cluster_counts(labels: pd.Series, meta_movie: pd.Series
                          ) -> pd.DataFrame:
    """One crosstab(movie x cluster); everything else is derived from it."""
    idx = labels.index.intersection(meta_movie.index)
    if len(idx) == 0:
        return pd.DataFrame()
    lab = labels.reindex(idx)
    mv = meta_movie.reindex(idx)
    return pd.crosstab(mv, lab)


def fingerprint_model(labels: pd.Series, meta: pd.DataFrame, pop_key: str,
                      analysis: str) -> tuple:
    """Return (cluster x group fingerprint rows, well-level rows, movie rows).

    `labels` is indexed by track_id and may cover more or fewer trajectories
    than the population: only the intersection is used, and the number of
    shared trajectories is reported so that partial eligibility is visible.
    """
    design = population_design(meta, pop_key)
    if design.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    keep = population_mask(meta, pop_key)
    meta_movie = meta.loc[keep, "movie_id"]
    C = _movie_cluster_counts(labels, meta_movie)
    if C.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    C = C.reindex(index=design.movie_id, fill_value=0)
    clusters = list(C.columns)
    counts = C.to_numpy(float)

    # denominators.  `labelled` is the model's own population restricted to
    # this evaluation population (= multi-state trajectories for ms models);
    # `parent` is every trajectory of the evaluation population in that movie.
    labelled = counts.sum(axis=1)
    parent = design.n_parent.to_numpy(float)

    movie = pd.DataFrame({
        "movie_id": np.repeat(design.movie_id.to_numpy(), len(clusters)),
        "well_id": np.repeat(design.well_id.to_numpy(), len(clusters)),
        "group": np.repeat(design.group.to_numpy(), len(clusters)),
        "session": np.repeat(design.session.to_numpy(), len(clusters)),
        "cluster": np.tile(np.array(clusters, dtype=object), len(design)),
        "n": counts.ravel(),
        "denominator_labelled": np.repeat(labelled, len(clusters)),
        "denominator_parent": np.repeat(parent, len(clusters)),
    })
    with np.errstate(invalid="ignore", divide="ignore"):
        movie["p_conditional"] = np.where(movie.denominator_labelled > 0,
                                          movie.n / movie.denominator_labelled,
                                          np.nan)
        movie["p_unconditional"] = np.where(movie.denominator_parent > 0,
                                            movie.n / movie.denominator_parent,
                                            np.nan)

    # ---- well level: pooled within the well, not a mean of movie means
    well = movie.groupby(["well_id", "group", "session", "cluster"],
                         observed=True).agg(
        n=("n", "sum"),
        denominator_labelled=("denominator_labelled", "sum"),
        denominator_parent=("denominator_parent", "sum"),
        n_movies=("movie_id", "nunique")).reset_index()
    with np.errstate(invalid="ignore", divide="ignore"):
        well["p_conditional"] = np.where(well.denominator_labelled > 0,
                                         well.n / well.denominator_labelled,
                                         np.nan)
        well["p_unconditional"] = np.where(well.denominator_parent > 0,
                                           well.n / well.denominator_parent,
                                           np.nan)

    # ---- group (condition) level, three weightings kept apart
    gw = well.groupby(["group", "cluster"], observed=True)
    gm = movie.groupby(["group", "cluster"], observed=True)
    fp = pd.DataFrame({
        "p_equal_well": gw.p_conditional.mean(),
        "p_equal_well_unconditional": gw.p_unconditional.mean(),
        "p_well_sd": gw.p_conditional.std(ddof=1),
        "p_well_min": gw.p_conditional.min(),
        "p_well_max": gw.p_conditional.max(),
        "n_wells": gw.well_id.nunique(),
        "p_equal_movie": gm.p_conditional.mean(),
        "p_equal_movie_unconditional": gm.p_unconditional.mean(),
        "p_movie_sd": gm.p_conditional.std(ddof=1),
        "n_movies": gm.movie_id.nunique(),
        "n_movies_present": gm.n.apply(lambda s: int((s > 0).sum())),
        "n": gm.n.sum(),
        "denominator_labelled": gm.denominator_labelled.sum(),
        "denominator_parent": gm.denominator_parent.sum(),
        "n_sessions": gm.session.nunique(),
    }).reset_index()
    fp["n_wells_present"] = (well[well.n > 0].groupby(["group", "cluster"],
                                                      observed=True)
                             .well_id.nunique()
                             .reindex(pd.MultiIndex.from_frame(
                                 fp[["group", "cluster"]]))
                             .fillna(0).to_numpy())
    with np.errstate(invalid="ignore", divide="ignore"):
        fp["p_trajectory"] = np.where(fp.denominator_labelled > 0,
                                      fp.n / fp.denominator_labelled, np.nan)
        fp["p_trajectory_unconditional"] = np.where(
            fp.denominator_parent > 0, fp.n / fp.denominator_parent, np.nan)
    fp["is_noise_category"] = fp.cluster.astype(str).isin(NOISE_LABELS)
    fp["analysis"] = analysis
    # for global models conditional and unconditional coincide by definition
    fp["prevalence_types_identical"] = analysis == "global"
    return fp, well, movie


def shared_trajectories(labels: pd.Series, meta: pd.DataFrame,
                        pop_key: str) -> tuple:
    """(n shared with the population, n in the population) for eligibility."""
    keep = population_mask(meta, pop_key)
    pop_ids = meta.index[keep]
    return int(len(labels.index.intersection(pop_ids))), int(len(pop_ids))

