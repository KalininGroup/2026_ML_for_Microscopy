"""Biological prevalence, well-level analysis and experimental repeatability.

The **well** is the unit of biological replication.  Trajectories from one well
share a monolayer, a dilution and an imaging session, so pooled
trajectory-weighted proportions are reported *alongside* equal-well-weighted
summaries but never in place of them.

Unassigned HDBSCAN points are carried as an explicit ``noise`` category in the
primary prevalence vector, so that variation in the unassigned fraction cannot
be hidden by renormalisation.  A conditional version (assigned points only) is
reported separately.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

GROUPINGS = ["well_id", "movie_id", "session", "condition", "virus",
             "cell_line", "virus_state", "variant", "cell_condition",
             "frame_interval_ms"]

NOISE = "noise"


def _labels_as_category(labels: pd.Series) -> pd.Series:
    s = labels.astype(object)
    return s.where(s != -1, NOISE).astype(str)


# ------------------------------------------------------------- prevalence
def prevalence(labels: pd.Series, meta: pd.DataFrame, by: str,
               conditional: bool = False) -> pd.DataFrame:
    """Counts, denominators and proportions of each cluster within each group."""
    lab = _labels_as_category(labels)
    if conditional:
        lab = lab[lab != NOISE]
    g = meta.loc[lab.index, by].astype(str)
    tab = pd.crosstab(g, lab)
    denom = tab.sum(axis=1)
    out = tab.stack().rename("n").reset_index()
    out.columns = ["group", "cluster", "n"]
    out["denominator"] = out["group"].map(denom).astype(float)
    out["proportion"] = np.where(out["denominator"] > 0,
                                 out["n"] / out["denominator"], np.nan)
    out["grouping"] = by
    out["basis"] = "conditional_on_assigned" if conditional else "all_eligible"
    return out[["grouping", "group", "cluster", "n", "denominator",
                "proportion", "basis"]]


def prevalence_all(labels: pd.Series, meta: pd.DataFrame,
                   groupings=GROUPINGS, with_noise: bool = True) -> pd.DataFrame:
    """Prevalence over every requested grouping, plus global and
    single/multi-state strata."""
    parts = []
    lab = _labels_as_category(labels)
    tot = lab.value_counts()
    parts.append(pd.DataFrame({"grouping": "global", "group": "all",
                               "cluster": tot.index, "n": tot.values,
                               "denominator": len(lab),
                               "proportion": tot.values / len(lab),
                               "basis": "all_eligible"}))
    for by in groupings:
        if by in meta.columns:
            parts.append(prevalence(labels, meta, by))
    if "is_multistate" in meta.columns:
        for val, name in [(0, "single_state"), (1, "multi_state")]:
            idx = meta.index[(meta.is_multistate == val)].intersection(labels.index)
            if len(idx) == 0:
                continue
            sub = _labels_as_category(labels.loc[idx])
            c = sub.value_counts()
            parts.append(pd.DataFrame({"grouping": "state_stratum", "group": name,
                                       "cluster": c.index, "n": c.values,
                                       "denominator": len(sub),
                                       "proportion": c.values / len(sub),
                                       "basis": "all_eligible"}))
    if with_noise and (labels == -1).any():
        for by in ["well_id", "condition", "cell_condition", "session"]:
            if by in meta.columns:
                parts.append(prevalence(labels, meta, by, conditional=True))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------- well-level vectors
def well_vectors(labels: pd.Series, meta: pd.DataFrame,
                 conditional: bool = False) -> pd.DataFrame:
    """Cluster prevalence vector per well (rows sum to 1)."""
    lab = _labels_as_category(labels)
    if conditional:
        lab = lab[lab != NOISE]
    w = meta.loc[lab.index, "well_id"].astype(str)
    tab = pd.crosstab(w, lab)
    return tab.div(tab.sum(axis=1).replace(0, np.nan), axis=0)


def well_design(meta: pd.DataFrame) -> pd.DataFrame:
    cols = ["well_id", "session", "cell_line", "replicate", "condition",
            "virus", "variant", "virus_state", "cell_condition"]
    d = (meta[[c for c in cols if c in meta.columns]]
         .drop_duplicates("well_id").set_index("well_id"))
    d["n_tracks"] = meta.groupby("well_id").size()
    return d


def condition_summary(W: pd.DataFrame, design: pd.DataFrame,
                      by: str = "cell_condition") -> pd.DataFrame:
    """Equal-well-weighted condition means, with between-well spread."""
    d = design.reindex(W.index)
    rows = []
    for cond, g in W.groupby(d[by]):
        for cl in W.columns:
            v = g[cl].dropna()
            rows.append(dict(condition=cond, cluster=cl, n_wells=len(v),
                             mean_prevalence_equal_well=float(v.mean()),
                             sd_between_wells=float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                             median=float(v.median()), min=float(v.min()),
                             max=float(v.max()),
                             range=float(v.max() - v.min())))
    return pd.DataFrame(rows)


def pooled_condition_summary(labels: pd.Series, meta: pd.DataFrame,
                             by: str = "cell_condition") -> pd.DataFrame:
    """Trajectory-weighted (pooled) proportions - reported for contrast only."""
    p = prevalence(labels, meta, by)
    return p.rename(columns={"group": "condition",
                             "proportion": "pooled_proportion_trajectory_weighted"})


# ------------------------------------------------------------------- JSD
def js_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Square root of the Jensen-Shannon divergence, log base 2; in [0, 1]."""
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    ok = np.isfinite(p) & np.isfinite(q)
    p, q = p[ok], q[ok]
    if p.sum() <= 0 or q.sum() <= 0:
        return np.nan
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    jsd = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    return float(np.sqrt(max(jsd, 0.0)))


def pairwise_well_distances(W: pd.DataFrame, design: pd.DataFrame,
                            by: str = "cell_condition") -> pd.DataFrame:
    """Every well pair, labelled by whether it is within condition, within
    session, or both."""
    d = design.reindex(W.index)
    rows = []
    for a, b in itertools.combinations(W.index, 2):
        rows.append(dict(
            well_a=a, well_b=b,
            distance=js_distance(W.loc[a].to_numpy(), W.loc[b].to_numpy()),
            condition_a=d.loc[a, by], condition_b=d.loc[b, by],
            session_a=d.loc[a, "session"], session_b=d.loc[b, "session"],
            cell_a=d.loc[a, "cell_line"], cell_b=d.loc[b, "cell_line"],
            same_condition=bool(d.loc[a, by] == d.loc[b, by]),
            same_session=bool(d.loc[a, "session"] == d.loc[b, "session"]),
            same_cell=bool(d.loc[a, "cell_line"] == d.loc[b, "cell_line"])))
    P = pd.DataFrame(rows)
    P["comparison"] = np.select(
        [P.same_condition & P.same_session,
         P.same_condition & ~P.same_session,
         ~P.same_condition & P.same_session],
        ["A_within_condition_within_session",
         "B_within_condition_between_session",
         "C_between_condition_within_session"],
        default="D_between_condition_between_session")
    return P


def repeatability_summary(P: pd.DataFrame) -> pd.DataFrame:
    """Distance distributions per comparison class, and separation ratios.

    Condition groups contributing more wells generate more pairs; the
    per-condition means are therefore also averaged across conditions so that
    a large group cannot dominate by pair count alone.
    """
    rows = []
    for name, g in P.groupby("comparison"):
        v = g.distance.dropna()
        rows.append(dict(comparison=name, n_pairs=len(v),
                         mean=float(v.mean()) if len(v) else np.nan,
                         median=float(v.median()) if len(v) else np.nan,
                         sd=float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                         q25=float(v.quantile(.25)) if len(v) else np.nan,
                         q75=float(v.quantile(.75)) if len(v) else np.nan,
                         min=float(v.min()) if len(v) else np.nan,
                         max=float(v.max()) if len(v) else np.nan))
    S = pd.DataFrame(rows)

    # condition-balanced means (each condition contributes once)
    within = P[P.same_condition]
    wb = within.groupby("condition_a").distance.mean()
    between = P[~P.same_condition]
    bb = (between.assign(pair=between.apply(
        lambda r: " vs ".join(sorted([str(r.condition_a), str(r.condition_b)])), axis=1))
        .groupby("pair").distance.mean())
    S.attrs["within_balanced_mean"] = float(wb.mean()) if len(wb) else np.nan
    S.attrs["between_balanced_mean"] = float(bb.mean()) if len(bb) else np.nan
    return S


def separation_ratio(P: pd.DataFrame) -> dict:
    """Descriptive separation-to-repeatability ratio R, computed three ways."""
    def mean_of(mask):
        v = P.loc[mask, "distance"].dropna()
        return float(v.mean()) if len(v) else np.nan

    w_all = mean_of(P.same_condition)
    w_within_sess = mean_of(P.same_condition & P.same_session)
    w_between_sess = mean_of(P.same_condition & ~P.same_session)
    b_all = mean_of(~P.same_condition)
    b_within_sess = mean_of((~P.same_condition) & P.same_session)

    def ratio(b, w):
        if not np.isfinite(b) or not np.isfinite(w):
            return np.nan
        if w < 1e-6:
            return np.inf        # flagged by the caller; the ratio is meaningless
        return b / w

    return dict(
        within_condition_mean=w_all,
        within_condition_within_session_mean=w_within_sess,
        within_condition_between_session_mean=w_between_sess,
        between_condition_mean=b_all,
        between_condition_within_session_mean=b_within_sess,
        R_overall=ratio(b_all, w_all),
        R_within_session=ratio(b_within_sess, w_within_sess),
        within_condition_near_zero=bool(np.isfinite(w_all) and w_all < 1e-6))


def d1_d2_repeatability(W: pd.DataFrame, design: pd.DataFrame,
                        by: str = "condition") -> pd.DataFrame:
    """Calu-3 D1 versus D2: the same biological condition across sessions."""
    d = design.reindex(W.index)
    calu = d[d.cell_line.astype(str).str.startswith("Calu")]
    rows = []
    for cond, g in calu.groupby(by):
        d1 = g[g.replicate == "D1"].index
        d2 = g[g.replicate == "D2"].index
        if not len(d1) or not len(d2):
            continue
        cross = [js_distance(W.loc[a].to_numpy(), W.loc[b].to_numpy())
                 for a in d1 for b in d2]
        w1 = [js_distance(W.loc[a].to_numpy(), W.loc[b].to_numpy())
              for a, b in itertools.combinations(d1, 2)]
        w2 = [js_distance(W.loc[a].to_numpy(), W.loc[b].to_numpy())
              for a, b in itertools.combinations(d2, 2)]
        c1 = W.loc[d1].mean(axis=0).to_numpy()
        c2 = W.loc[d2].mean(axis=0).to_numpy()
        within = np.nanmean(w1 + w2) if (w1 + w2) else np.nan
        rows.append(dict(condition=cond, n_wells_D1=len(d1), n_wells_D2=len(d2),
                         centroid_distance_D1_D2=js_distance(c1, c2),
                         mean_cross_session_distance=float(np.nanmean(cross)),
                         mean_within_session_distance=within,
                         ratio_cross_over_within=(float(np.nanmean(cross)) / within
                                                  if np.isfinite(within) and within > 1e-6
                                                  else np.nan)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------- enrichment
def cluster_enrichment(labels: pd.Series, meta: pd.DataFrame,
                       by: str = "cell_condition") -> pd.DataFrame:
    """Per-cluster, per-condition enrichment with replicate support.

    ``n_wells_present`` / ``n_movies_present`` / ``n_sessions_present`` make it
    possible to tell a genuinely condition-enriched cluster from one carried by
    a single movie.  Absence is reported as absence, never as exclusivity.
    """
    lab = _labels_as_category(labels)
    m = meta.loc[lab.index]
    glob = lab.value_counts(normalize=True)
    rows = []
    for cl in sorted(lab.unique()):
        inc = lab == cl
        sub = m[inc]
        for cond, g in m.groupby(by):
            k = int(inc.loc[g.index].sum())
            n = len(g)
            p = k / n if n else np.nan
            gp = float(glob.get(cl, np.nan))
            rows.append(dict(
                cluster=cl, condition=cond, n_in_condition=k,
                condition_denominator=n, prevalence=p,
                global_prevalence=gp,
                enrichment_ratio=(p / gp) if gp and np.isfinite(p) and gp > 0 else np.nan,
                absolute_difference=p - gp if np.isfinite(p) else np.nan,
                observed=k > 0,
                n_wells_in_condition=int(g.well_id.nunique()),
                n_wells_with_cluster=int(sub.loc[sub.index.intersection(g.index),
                                                 "well_id"].nunique()),
                n_movies_with_cluster=int(sub.loc[sub.index.intersection(g.index),
                                                  "movie_id"].nunique())))
    E = pd.DataFrame(rows)
    tot = (E.groupby("cluster")
           .agg(global_n=("n_in_condition", "sum"),
                n_conditions_present=("observed", "sum"),
                n_conditions=("observed", "size")).reset_index())
    mm = m.assign(_c=lab.values)
    supp = (pd.DataFrame({
        "n_wells_total": mm.groupby("_c").well_id.nunique(),
        "n_movies_total": mm.groupby("_c").movie_id.nunique(),
        "n_sessions_total": mm.groupby("_c").session.nunique()})
        .rename_axis("cluster").reset_index())
    E = E.merge(tot, on="cluster", how="left").merge(supp, on="cluster", how="left")
    # largest single-movie share: flags a cluster carried by one field of view
    cnt = m.assign(_c=lab.values).groupby(["_c", "movie_id"]).size()
    share = (cnt.groupby(level=0).apply(lambda s: float(s.max()) / float(s.sum()))
             .rename("max_single_movie_share"))
    share.index.name = "cluster"
    return E.merge(share.reset_index(), on="cluster", how="left")
