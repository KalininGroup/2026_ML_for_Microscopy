"""Preprocessing, encoding and PCA for the full-dataset analysis.

One principal preprocessing strategy is used throughout this stage:

1. **Redundancy reduction** (conditional, corrected): ``occupancy_entropy`` is
   always dropped because it is an exact deterministic function of the four
   occupancies; the global gap-aware segment D is dropped *only when F1 is
   also present*, because it duplicates ``D_effective_100ms``.
2. **Marginal transformations**, exactly those validated in the pilot.  The
   ``log`` shift is fitted once on the training population and recorded.
3. **Compositional treatment**: Hellinger (element-wise square root) of the
   four time occupancies.  Chosen over ilr because almost every trajectory has
   at least one structural zero, which ilr cannot represent without an
   arbitrary replacement constant.
4. **Categorical encoding**: *symmetric full one-hot*, all four levels, no
   reference level.  Euclidean distance between any two distinct states is then
   identical, which a reference-level encoding does not achieve.
5. **Standard scaling** (mean/SD) of every column.  One scaler is fitted on the
   whole eligible population; never per well, session, virus or condition.
6. **Group rescaling to degrees of freedom.**  A plain numeric column carries
   one degree of freedom and, after standard scaling, one unit of variance.  A
   4-part composition carries three (it is closed), and a symmetric 4-level
   one-hot group also carries three (the indicators sum to one).  Each such
   group is therefore rescaled so that its *total* variance equals its degrees
   of freedom rather than its column count.  This makes the symmetric encoding
   contribute exactly as much variance as the pilot's reference-level encoding
   while removing the asymmetry.
7. **Equal block weighting** for combined fingerprints: block *i*, carrying
   ``d_i`` degrees of freedom after step 6, is multiplied by ``1/sqrt(d_i)`` so
   every fingerprint contributes one unit of total variance regardless of how
   many columns its encoding produces.

No whitening is applied at any point.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import STATES

# ------------------------------------------------------------------ manifest
#: (column, block, group, transform, role)
PRIMARY_SPECS = [
    ("D_effective_100ms", "F1", "mobility", "log", "numeric"),
    ("alpha_nonnegative", "F1", "diffusion_scaling", "identity", "numeric"),
    ("radius_gyration_um", "F1", "spatial_extent", "log", "numeric"),
    ("asymmetry_wagner", "F1", "geometry", "log1p", "numeric"),
    ("displacement_autocorr_normalized", "F1", "directionality", "identity", "numeric"),
    ("trajectory_complexity_index", "F1", "complexity", "identity", "numeric"),
    ("time_frac_immobile", "F2", "occupancy", "sqrt", "composition"),
    ("time_frac_confined", "F2", "occupancy", "sqrt", "composition"),
    ("time_frac_free", "F2", "occupancy", "sqrt", "composition"),
    ("time_frac_directed", "F2", "occupancy", "sqrt", "composition"),
    ("occupancy_entropy", "F2", "occupancy_diversity", "identity", "numeric"),
    ("global_D_dcmss_gap_aware_time_weighted_mean", "F2", "state_mobility", "log", "numeric"),
    ("global_mss_slope_median", "F2", "state_scaling", "identity", "numeric"),
    ("switching_rate_per_s", "F3", "switching", "log1p", "numeric"),
    ("longest_run_fraction", "F3", "persistence", "identity", "numeric"),
    ("first_state", "F3", "boundary_state", "identity", "categorical"),
    ("final_state", "F3", "boundary_state", "identity", "categorical"),
    ("half_mobility_change_normalized", "F3", "mobility_change", "identity", "numeric"),
]

#: Conditional redundancy drops, corrected per the pilot's evidence standard.
#: A drop applies only when its counterpart is actually present.
REDUNDANCY_DROPS = {
    "occupancy_entropy": dict(
        duplicates="the four time_frac_* parts",
        requires=[f"time_frac_{s}" for s in STATES],
        kind="exact mathematical dependency"),
    "global_D_dcmss_gap_aware_time_weighted_mean": dict(
        duplicates="D_effective_100ms",
        requires=["D_effective_100ms"],
        kind="Spearman 0.987 pooled, 0.986 in the worst pilot subpopulation"),
}


#: Targeted supplementary temporal representation (Stage 5 only).
#: Transition *direction* and temporal *ordering* are represented explicitly.
#: Mathematically redundant versions of the same transition quantity are
#: deliberately excluded; the full 12-way transition matrix and the dwell-time
#: descriptors are retained in the feature tables for interpretation instead.
TEMPORAL_SPECS = [
    ("switching_rate_per_s", "T", "switching", "log1p", "numeric"),
    ("longest_run_fraction", "T", "persistence", "identity", "numeric"),
    ("rate_toward_immobile_per_s", "T", "transition_direction", "log1p", "numeric"),
    ("rate_away_immobile_per_s", "T", "transition_direction", "log1p", "numeric"),
    ("rate_immediate_reversals_per_s", "T", "transition_direction", "log1p", "numeric"),
    ("half_change_frac_immobile", "T", "occupancy_change", "identity", "zerosum"),
    ("half_change_frac_confined", "T", "occupancy_change", "identity", "zerosum"),
    ("half_change_frac_free", "T", "occupancy_change", "identity", "zerosum"),
    ("half_change_frac_directed", "T", "occupancy_change", "identity", "zerosum"),
    ("first_state", "T", "boundary_state", "identity", "categorical"),
    ("final_state", "T", "boundary_state", "identity", "categorical"),
]


def _helmert(D: int) -> np.ndarray:
    """Orthonormal basis of the subspace orthogonal to the all-ones vector."""
    V = np.zeros((D, D - 1))
    for i in range(D - 1):
        V[: i + 1, i] = 1.0 / (i + 1)
        V[i + 1, i] = -1.0
        V[:, i] /= np.linalg.norm(V[:, i])
    return V


def specs_for(combination: str) -> list[tuple]:
    if combination == "T":
        return list(TEMPORAL_SPECS)
    if combination == "T+F2":
        return list(TEMPORAL_SPECS) + [s for s in PRIMARY_SPECS if s[1] == "F2"]
    blocks = combination.split("+")
    return [s for s in PRIMARY_SPECS if s[1] in blocks]


def reduce_redundancy(specs: list[tuple]) -> tuple[list[tuple], list[str]]:
    present = {s[0] for s in specs}
    removed = [c for c, d in REDUNDANCY_DROPS.items()
               if c in present and set(d["requires"]).issubset(present - {c})]
    return [s for s in specs if s[0] not in removed], removed


def required_columns(specs: list[tuple]) -> list[str]:
    return [s[0] for s in specs]


# ---------------------------------------------------------------- transforms
def apply_transform(x: np.ndarray, kind: str, state: dict) -> np.ndarray:
    if kind == "identity":
        return x
    if kind == "sqrt":
        return np.sqrt(np.clip(x, 0.0, None))
    if kind == "log1p":
        return np.log1p(np.clip(x, 0.0, None))
    if kind == "log":
        eps = state.get("log_shift")
        if eps is None:
            pos = x[np.isfinite(x) & (x > 0)]
            eps = float(np.min(pos)) / 2.0 if pos.size else 1.0
            state["log_shift"] = eps
        return np.log(np.clip(x, 0.0, None) + eps)
    raise ValueError(f"unknown transform {kind!r}")


# --------------------------------------------------------------- preprocessor
@dataclass
class Preprocessor:
    """Fit/transform pipeline for one fingerprint representation."""

    combination: str
    reduce: bool = True
    block_weighting: bool = True
    specs: list = field(default_factory=list)
    removed: list = field(default_factory=list)
    state_: dict = field(default_factory=dict)
    columns_: list = field(default_factory=list)
    col_block_: dict = field(default_factory=dict)
    col_group_: dict = field(default_factory=dict)
    fitted_: bool = False

    def __post_init__(self):
        s = specs_for(self.combination)
        if self.reduce:
            s, self.removed = reduce_redundancy(s)
        self.specs = s

    # -- eligibility ------------------------------------------------------
    def required(self) -> list[str]:
        return required_columns(self.specs)

    def eligible_index(self, X: pd.DataFrame) -> pd.Index:
        cols = [c for c in self.required() if c in X.columns]
        sub = X[cols].replace([np.inf, -np.inf], np.nan)
        return X.index[sub.notna().all(axis=1)]

    # -- encoding ---------------------------------------------------------
    def _encode(self, X: pd.DataFrame, fit: bool) -> pd.DataFrame:
        pieces, blocks, groups = [], {}, {}
        comp_cols = [s for s in self.specs if s[4] == "composition"]
        zero_cols = [s for s in self.specs if s[4] == "zerosum"]

        for col, block, group, kind, role in self.specs:
            if role in ("composition", "zerosum"):
                continue
            if role == "categorical":
                levels = STATES
                ind = pd.DataFrame(
                    {f"{col}__{lv}": (X[col].astype(str) == lv).astype(float)
                     for lv in levels}, index=X.index)
                key = f"cat::{col}"
                ind = self._scale_group(ind, key, fit, dof=len(levels) - 1)
                pieces.append(ind)
                for c in ind.columns:
                    blocks[c] = block
                    groups[c] = group
                continue
            st = self.state_.setdefault(f"tr::{col}", {})
            v = apply_transform(pd.to_numeric(X[col], errors="coerce")
                                .to_numpy(float), kind, st)
            s = pd.Series(v, index=X.index, name=col)
            s = self._scale_group(s.to_frame(), f"num::{col}", fit, dof=1)
            pieces.append(s)
            blocks[col] = block
            groups[col] = group

        if comp_cols:
            Pm = X[[c[0] for c in comp_cols]].astype(float)
            H = Pm.pow(0.5).add_prefix("sqrt_")
            H = self._scale_group(H, "comp::occupancy", fit, dof=Pm.shape[1] - 1)
            pieces.append(H)
            for c in H.columns:
                blocks[c] = "F2"
                groups[c] = "occupancy"

        if zero_cols:
            # The four early-to-late occupancy changes sum identically to zero.
            # Project onto an orthonormal basis of that 3-dimensional subspace
            # so the representation is non-singular and no part is privileged.
            names = [c[0] for c in zero_cols]
            Z = X[names].astype(float).to_numpy()
            V = _helmert(len(names))
            C = pd.DataFrame(Z @ V, index=X.index,
                             columns=[f"occ_change_contrast{i+1}" for i in range(V.shape[1])])
            blk = zero_cols[0][1]
            C = self._scale_group(C, "zerosum::occ_change", fit, dof=V.shape[1])
            pieces.append(C)
            for c in C.columns:
                blocks[c] = blk
                groups[c] = "occupancy_change"

        D = pd.concat(pieces, axis=1)
        if fit:
            self.columns_ = list(D.columns)
            self.col_block_ = blocks
            self.col_group_ = groups
        return D[self.columns_]

    def _scale_group(self, G: pd.DataFrame, key: str, fit: bool, dof: int) -> pd.DataFrame:
        """Standard-scale each column, then rescale the group to ``dof`` units
        of total variance."""
        st = self.state_.setdefault(key, {})
        if fit:
            st["mean"] = G.mean(axis=0).to_dict()
            sd = G.std(axis=0, ddof=0)
            sd = sd.where(sd > 1e-12, 1.0)
            st["sd"] = sd.to_dict()
            st["dof"] = dof
            st["n_cols"] = G.shape[1]
            st["group_scale"] = float(np.sqrt(dof / G.shape[1])) if G.shape[1] else 1.0
        Z = (G - pd.Series(st["mean"])) / pd.Series(st["sd"])
        return Z * st["group_scale"]

    # -- public API -------------------------------------------------------
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        idx = self.eligible_index(X)
        D = self._encode(X.loc[idx], fit=True)
        if self.block_weighting:
            D = self._apply_block_weights(D, fit=True)
        self.fitted_ = True
        return D

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("preprocessor is not fitted")
        idx = self.eligible_index(X)
        D = self._encode(X.loc[idx], fit=False)
        if self.block_weighting:
            D = self._apply_block_weights(D, fit=False)
        return D

    def _apply_block_weights(self, D: pd.DataFrame, fit: bool) -> pd.DataFrame:
        if fit:
            dof = {}
            for key, st in self.state_.items():
                if "dof" not in st:
                    continue
                kind, name = key.split("::", 1)
                if kind == "comp":
                    blk = "F2"
                elif kind == "zerosum":
                    blk = next(s[1] for s in self.specs if s[4] == "zerosum")
                else:
                    blk = next(s[1] for s in self.specs if s[0] == name)
                dof[blk] = dof.get(blk, 0) + st["dof"]
            self.state_["block_dof"] = dof
            self.state_["block_weight"] = {
                b: (1.0 / np.sqrt(d)) if len(dof) > 1 and d > 0 else 1.0
                for b, d in dof.items()}
        w = self.state_["block_weight"]
        return D.mul(pd.Series({c: w[self.col_block_[c]] for c in D.columns}), axis=1)

    # -- reporting --------------------------------------------------------
    def report(self) -> pd.DataFrame:
        rows = []
        for col, block, group, kind, role in self.specs:
            if role == "categorical":
                st = self.state_[f"cat::{col}"]
                rows.append(dict(column=col, block=block, group=group,
                                 role=role, transform="symmetric_one_hot",
                                 encoded_columns=st["n_cols"], dof=st["dof"],
                                 group_scale=st["group_scale"], log_shift=np.nan))
            elif role in ("composition", "zerosum"):
                continue
            else:
                st = self.state_.get(f"num::{col}", {})
                tr = self.state_.get(f"tr::{col}", {})
                rows.append(dict(column=col, block=block, group=group, role=role,
                                 transform=kind, encoded_columns=1, dof=1,
                                 group_scale=st.get("group_scale", 1.0),
                                 log_shift=tr.get("log_shift", np.nan)))
        comp = [s for s in self.specs if s[4] == "composition"]
        if comp:
            st = self.state_["comp::occupancy"]
            rows.append(dict(column="+".join(c[0] for c in comp), block="F2",
                             group="occupancy", role="composition",
                             transform="hellinger_sqrt", encoded_columns=st["n_cols"],
                             dof=st["dof"], group_scale=st["group_scale"],
                             log_shift=np.nan))
        zs = [s for s in self.specs if s[4] == "zerosum"]
        if zs:
            st = self.state_["zerosum::occ_change"]
            rows.append(dict(column="+".join(c[0] for c in zs), block=zs[0][1],
                             group="occupancy_change", role="zerosum",
                             transform="orthonormal_contrasts",
                             encoded_columns=st["n_cols"], dof=st["dof"],
                             group_scale=st["group_scale"], log_shift=np.nan))
        R = pd.DataFrame(rows)
        R["combination"] = self.combination
        R["block_weight"] = R.block.map(self.state_.get("block_weight", {}))
        R["block_dof"] = R.block.map(self.state_.get("block_dof", {}))
        return R


# ---------------------------------------------------------------------- PCA
def fit_pca(D: pd.DataFrame, variance_target: float = 0.90, seed: int = 42):
    """Unwhitened PCA; returns (model, scores, variance table, n_components)."""
    from sklearn.decomposition import PCA
    X = D.to_numpy(float)
    full = PCA(n_components=min(X.shape), svd_solver="full", random_state=seed).fit(X)
    ev = full.explained_variance_ratio_
    cum = np.cumsum(ev)
    n = int(np.searchsorted(cum, variance_target - 1e-12) + 1)
    n = max(1, min(n, len(ev)))
    scores = pd.DataFrame(full.transform(X)[:, :n], index=D.index,
                          columns=[f"PC{i+1}" for i in range(n)])
    table = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(ev))],
        "explained_variance": full.explained_variance_,
        "explained_variance_ratio": ev,
        "cumulative_ratio": cum,
        "retained": [i < n for i in range(len(ev))]})
    return full, scores, table, n


def effective_rank(ev: np.ndarray) -> float:
    """Participation ratio of the eigenvalue spectrum."""
    ev = np.asarray(ev, float)
    return float(ev.sum() ** 2 / np.sum(ev ** 2)) if ev.sum() > 0 else np.nan
