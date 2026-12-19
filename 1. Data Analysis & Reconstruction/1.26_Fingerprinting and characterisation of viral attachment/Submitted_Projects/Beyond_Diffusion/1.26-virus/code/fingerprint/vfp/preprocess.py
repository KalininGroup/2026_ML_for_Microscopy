"""Preprocessing of fingerprint feature matrices.

Pipeline, in order:

1.  column assembly from a manifest (never by row position; always by track_id);
2.  missing-data policy (complete case, or median imputation with indicators);
3.  compositional treatment of the state occupancies;
4.  one-hot encoding of the categorical boundary states;
5.  marginal transformation of the remaining numeric descriptors;
6.  centring and scaling (standard or robust);
7.  optional block weighting w_i = 1 / sqrt(p_i).

Every step is fitted on a training index only and stored, so that the exact
same transformation can be reapplied to held-out trajectories (needed for the
stability analysis, where preprocessing must be refitted inside each resample).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

from .config import STATES
from .manifests import FeatureSpec

OCCUPANCY = [f"time_frac_{s}" for s in STATES]


# ------------------------------------------------------------------ transforms
def _apply_transform(x: np.ndarray, kind: str, state: dict) -> np.ndarray:
    """Apply a marginal transformation, using (and filling) a fitted state."""
    if kind == "identity":
        return x
    if kind == "sqrt":
        return np.sqrt(np.clip(x, 0.0, None))
    if kind == "log1p":
        return np.log1p(np.clip(x, 0.0, None))
    if kind == "asinh":
        return np.arcsinh(x)
    if kind == "signed_log1p":
        return np.sign(x) * np.log1p(np.abs(x))
    if kind == "log":
        # Strictly positive quantities may still contain exact zeros (e.g. a
        # trajectory whose estimated mobility rounds to zero).  A single shift
        # fitted on the training data keeps the transform monotone and
        # reproducible; the shift is recorded rather than hidden.
        eps = state.get("log_shift")
        if eps is None:
            pos = x[np.isfinite(x) & (x > 0)]
            eps = float(np.min(pos)) / 2.0 if pos.size else 1.0
            state["log_shift"] = eps
        return np.log(np.clip(x, 0.0, None) + eps)
    if kind == "yeo-johnson":
        pt = state.get("pt")
        finite = np.isfinite(x)
        out = np.full_like(x, np.nan, dtype=float)
        if pt is None:
            pt = PowerTransformer(method="yeo-johnson", standardize=False)
            pt.fit(x[finite].reshape(-1, 1))
            state["pt"] = pt
            state["lambda"] = float(pt.lambdas_[0])
        out[finite] = pt.transform(x[finite].reshape(-1, 1)).ravel()
        return out
    raise ValueError(f"unknown transform: {kind}")


# --------------------------------------------------------------- composition
def _ilr_basis(D: int) -> np.ndarray:
    """Orthonormal (Helmert) contrast basis mapping clr coordinates to ilr."""
    V = np.zeros((D, D - 1))
    for i in range(D - 1):
        n = i + 1
        c = np.sqrt(n / (n + 1.0))
        V[: n, i] = c / n
        V[n, i] = -c
    return V


def composition_block(P: pd.DataFrame, mode: str, zero_delta: float = 1e-3
                      ) -> tuple[pd.DataFrame, dict]:
    """Transform a closed composition.

    ``raw``       the D fractions as-is (singular: they sum to one);
    ``hellinger`` the square roots of the fractions (sphere embedding, handles
                  structural zeros exactly, keeps one redundant direction);
    ``ilr``       D-1 orthonormal log-ratio coordinates; requires zero
                  replacement, which is a strong assumption in this dataset
                  because most trajectories occupy a single state.
    """
    info = {"mode": mode, "n_input_parts": P.shape[1]}
    if mode == "raw":
        return P.copy(), info
    if mode == "hellinger":
        return P.pow(0.5).add_prefix("sqrt_"), info
    if mode == "ilr":
        X = P.to_numpy(dtype=float)
        zero_frac = float(np.mean(X <= 0))
        Z = np.where(X <= 0, zero_delta, X)
        Z = Z / Z.sum(axis=1, keepdims=True)
        clr = np.log(Z) - np.log(Z).mean(axis=1, keepdims=True)
        V = _ilr_basis(P.shape[1])
        out = pd.DataFrame(clr @ V, index=P.index,
                           columns=[f"ilr{i+1}_occupancy" for i in range(P.shape[1] - 1)])
        info.update(zero_delta=zero_delta, zero_fraction=zero_frac)
        return out, info
    raise ValueError(f"unknown composition mode: {mode}")


# ----------------------------------------------------------------- the object
@dataclass
class PreprocessOptions:
    composition: str = "hellinger"      # raw | hellinger | ilr
    include_entropy: bool = True        # occupancy_entropy is a function of the composition
    scaler: str = "standard"            # standard | robust | none
    block_weighting: bool = False       # w_i = 1/sqrt(p_i) over fingerprint blocks
    weight_unit: str = "block"          # block | group
    missing: str = "complete_case"      # complete_case | median_impute
    add_missing_indicators: bool = False
    categorical_reference: str = "immobile"
    transforms: bool = True             # if False, every numeric column stays raw
    zero_delta: float = 1e-3


@dataclass
class Preprocessor:
    specs: list[FeatureSpec]
    options: PreprocessOptions = field(default_factory=PreprocessOptions)

    # fitted state
    fitted_: bool = False
    columns_: list[str] = field(default_factory=list)
    column_block_: dict = field(default_factory=dict)
    column_group_: dict = field(default_factory=dict)
    transform_state_: dict = field(default_factory=dict)
    center_: pd.Series | None = None
    scale_: pd.Series | None = None
    weights_: pd.Series | None = None
    impute_: pd.Series | None = None
    composition_info_: dict = field(default_factory=dict)
    dropped_constant_: list[str] = field(default_factory=list)

    # ---------------------------------------------------------------- assembly
    def _gather(self, fs) -> pd.DataFrame:
        cols = {}
        for s in self.specs:
            if s.column in cols:
                continue
            cols[s.column] = fs.column(s.column)
        X = pd.DataFrame(cols, index=fs.index)
        num = X.select_dtypes(include=["number"]).columns
        X[num] = X[num].replace([np.inf, -np.inf], np.nan)
        return X

    def complete_case_index(self, fs) -> pd.Index:
        """Trajectories with every manifest column available (finite / non-null)."""
        X = self._gather(fs)
        return X.index[X.notna().all(axis=1)]

    def _encode(self, X: pd.DataFrame, fit: bool) -> pd.DataFrame:
        o = self.options
        by_col = {s.column: s for s in self.specs}
        pieces: list[pd.DataFrame] = []
        block_of: dict[str, str] = {}
        group_of: dict[str, str] = {}

        def add(df: pd.DataFrame, block: str, group: str):
            pieces.append(df)
            for c in df.columns:
                block_of[c] = block
                group_of[c] = group

        # --- compositional part -------------------------------------------
        occ = [c for c in OCCUPANCY if c in X.columns]
        if len(occ) == len(OCCUPANCY):
            P = X[OCCUPANCY]
            C, info = composition_block(P, o.composition, o.zero_delta)
            if fit:
                self.composition_info_ = info
            add(C, "F2", "occupancy")
        elif occ:
            # partial composition: not closed, treat the parts as plain numerics
            add(X[occ], "F2", "occupancy")

        # --- categorical part ----------------------------------------------
        for c in [s.column for s in self.specs if s.role == "categorical" and s.column in X]:
            cats = [s for s in STATES if s != o.categorical_reference]
            D = pd.DataFrame(
                {f"{c}_is_{s}": (X[c].astype("object") == s).astype(float) for s in cats},
                index=X.index)
            D.loc[X[c].isna().to_numpy(), :] = np.nan
            add(D, by_col[c].block, by_col[c].group)

        # --- numeric part ----------------------------------------------------
        skip = set(OCCUPANCY) | {s.column for s in self.specs if s.role == "categorical"}
        if not o.include_entropy:
            skip.add("occupancy_entropy")
        num = [s.column for s in self.specs if s.column in X.columns and s.column not in skip]
        if num:
            N = pd.DataFrame(index=X.index)
            for c in num:
                kind = by_col[c].transform if o.transforms else "identity"
                st = self.transform_state_.setdefault(c, {}) if fit else \
                    self.transform_state_.get(c, {})
                N[c] = _apply_transform(X[c].to_numpy(dtype=float), kind, st)
            add(N, "", "")
            for c in num:
                block_of[c] = by_col[c].block
                group_of[c] = by_col[c].group

        Z = pd.concat(pieces, axis=1)
        if fit:
            self.column_block_ = block_of
            self.column_group_ = group_of
        return Z

    # -------------------------------------------------------------------- fit
    def fit(self, fs, index: pd.Index | None = None) -> "Preprocessor":
        X = self._gather(fs)
        if index is not None:
            X = X.loc[index]
        o = self.options

        if o.missing == "complete_case":
            X = X.loc[X.notna().all(axis=1)]
        Z = self._encode(X, fit=True)

        if o.missing == "median_impute":
            self.impute_ = Z.median(numeric_only=True)
            Z = Z.fillna(self.impute_)

        if o.scaler == "robust":
            self.center_ = Z.median()
            iqr = Z.quantile(0.75) - Z.quantile(0.25)
            self.scale_ = iqr.replace(0.0, np.nan)
        elif o.scaler == "standard":
            self.center_ = Z.mean()
            self.scale_ = Z.std(ddof=0).replace(0.0, np.nan)
        else:
            self.center_ = pd.Series(0.0, index=Z.columns)
            self.scale_ = pd.Series(1.0, index=Z.columns)

        self.dropped_constant_ = list(self.scale_.index[self.scale_.isna()])
        keep = [c for c in Z.columns if c not in self.dropped_constant_]
        self.columns_ = keep
        self.center_ = self.center_[keep]
        self.scale_ = self.scale_[keep]

        unit = (self.column_block_ if o.weight_unit == "block" else self.column_group_)
        if o.block_weighting:
            counts = pd.Series([unit[c] for c in keep], index=keep).value_counts()
            self.weights_ = pd.Series(
                [1.0 / np.sqrt(counts[unit[c]]) for c in keep], index=keep)
        else:
            self.weights_ = pd.Series(1.0, index=keep)
        self.fitted_ = True
        return self

    # -------------------------------------------------------------- transform
    def transform(self, fs, index: pd.Index | None = None) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("Preprocessor.transform called before fit")
        X = self._gather(fs)
        if index is not None:
            X = X.loc[index]
        o = self.options
        if o.missing == "complete_case":
            X = X.loc[X.notna().all(axis=1)]
        Z = self._encode(X, fit=False)
        missing_cols = [c for c in self.columns_ if c not in Z.columns]
        if missing_cols:
            raise ValueError(f"transform produced no column(s): {missing_cols}")
        Z = Z[self.columns_]
        if o.missing == "median_impute" and self.impute_ is not None:
            Z = Z.fillna(self.impute_[self.columns_])
        Z = (Z - self.center_) / self.scale_
        return Z * self.weights_

    def fit_transform(self, fs, index: pd.Index | None = None) -> pd.DataFrame:
        return self.fit(fs, index).transform(fs, index)

    # ----------------------------------------------------------------- report
    def report(self) -> pd.DataFrame:
        by_col = {s.column: s for s in self.specs}
        rows = []
        for c in self.columns_:
            src = c
            for k in by_col:
                if c == k or c.startswith(f"{k}_is_") or c == f"sqrt_{k}":
                    src = k
                    break
            s = by_col.get(src)
            rows.append({
                "output_column": c,
                "source_column": src,
                "block": self.column_block_.get(c, ""),
                "group": self.column_group_.get(c, ""),
                "role": s.role if s else "derived",
                "transform": (s.transform if s and s.role == "numeric" else
                              self.options.composition if "occupancy" in
                              self.column_group_.get(c, "") else "one-hot"),
                "log_shift": self.transform_state_.get(src, {}).get("log_shift", np.nan),
                "center": float(self.center_[c]),
                "scale": float(self.scale_[c]),
                "weight": float(self.weights_[c]),
            })
        return pd.DataFrame(rows)
