"""Cause inference: evidence scores, the three-stage model and the flat comparison.

Design (agreed in step 3 discussion):
  * Evidence scores are learnt on the twin only. Each one is a small L2-logistic model that separates
    one family of twin artifacts from twin sample cases, on a handful of features chosen by twin AUC.
      det    - hot pixels + column           (instrument)
      drift  - drift                          (instrument)
      optics - focus + astigmatism steps      (instrument)
      beam   - radiolysis + knock-on          (beam)
  * Stage 1 (beam or not): image odds from the evidence scores x metadata prior odds (naive-Bayes
    combination, as in cisTEM's posterior = likelihood x prior; the two terms are kept separate).
  * Stage 2 (instrument or sample, given not beam): logistic on the instrument evidence scores.
  * Flat comparison: one multinomial logistic on the same evidence scores.
Stacking uses out-of-fold evidence scores so stage 1/2 never see scores fitted on their own rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ORIGINS = ("sample", "instrument", "beam")
GROUP = {"au": "crystal", "si": "crystal", "sto": "crystal", "gr": "gr", "bio": "bio", "mof": "mof"}
EVIDENCE = {
    "det": ("hot_pixels", "column"),
    "drift": ("drift",),
    "optics": ("focus", "astigmatism"),
    "beam": ("radiolysis", "knock-on"),
}
INSTR_EV = ("det", "drift", "optics")

# Feature sets for the ablation. Prefixes refer to the families in features.py.
SETS = {
    "1 image only (S)": ("S",),
    "2 + temporal, Fourier, detector (no stage log)": ("S", "F", "Ti", "Li", "D"),
    "3 + stage log": ("S", "F", "Ti", "Li", "D", "T", "L", "P"),
}
META_COLS = ("M_kV", "M_dose_rate", "M_counts")


def columns(df: pd.DataFrame, prefixes) -> list[str]:
    out = []
    for c in df.columns:
        p = c.split("_")[0]
        if p in prefixes and c != "M_specimen" and pd.api.types.is_numeric_dtype(df[c]):
            if not c.endswith("_onset"):          # onset frame is a position, not a magnitude
                out.append(c)
    return out


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


class Prep:
    """Signed log, median imputation and robust scaling, fitted on the training rows only."""

    def fit(self, X: pd.DataFrame):
        Z = slog(X.astype(float))
        self.cols = [c for c in Z.columns if Z[c].notna().sum() >= 5 and Z[c].nunique() > 1]
        Z = Z[self.cols]
        self.med = Z.median()
        q = Z.quantile([0.25, 0.75])
        self.scale = (q.loc[0.75] - q.loc[0.25]).replace(0, np.nan).fillna(Z.std()).replace(0, 1).fillna(1)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = slog(X[self.cols].astype(float))
        Z = Z.fillna(self.med)
        return ((Z - self.med) / self.scale).clip(-8, 8)


class EvidenceScore:
    """One evidence family: top-k features by twin AUC (positives vs samples), then L2 logistic."""

    def __init__(self, k=5, C=0.3, max_corr=0.9):
        self.k, self.C, self.max_corr = k, C, max_corr

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.prep = Prep().fit(X)
        Z = self.prep.transform(X)
        # AUC of every column at once (Mann-Whitney on ranks)
        R = Z.rank().to_numpy()
        pos = y == 1
        n1, n0 = pos.sum(), (~pos).sum()
        auc_v = (R[pos].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
        auc = dict(zip(Z.columns, auc_v))
        order = list(Z.columns[np.argsort(-np.abs(auc_v - 0.5))])
        Rc = (R - R.mean(0)) / (R.std(0) + 1e-12)          # standardised ranks -> Spearman by dot product
        idx = {c: i for i, c in enumerate(Z.columns)}
        chosen = []
        for c in order:
            if len(chosen) >= self.k:
                break
            if all(abs(np.mean(Rc[:, idx[c]] * Rc[:, idx[d]])) < self.max_corr for d in chosen):
                chosen.append(c)
        self.features, self.auc = chosen, {c: auc[c] for c in chosen}
        self.lr = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000)
        self.lr.fit(Z[chosen], y)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.lr.decision_function(self.prep.transform(X)[self.features])

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = self.prep.transform(X)[self.features]
        return Z * self.lr.coef_[0]


# Step 4 fixes (set FIX = False to reproduce the pre-registered step 3 results).
#  1. beam evidence is built from CHANGE features only: damage is a change between frames, so features
#     that describe how frame 0 looks (specimen appearance) are not allowed to count as beam evidence.
#  2. the metadata prior gets a crystal term, so "no crystal beam case in the twin" is not capped by
#     regularisation of a shared intercept.
FIX = True
BIO_PRIOR_ONLY = False   # proposed fix 5, off unless approved
APPEARANCE = ("D_masked", "D_saturated", "D_camera_fixed", "F_df_ringstrength", "P_ambiguity")


def is_appearance(c: str) -> bool:
    return c.endswith("_0") or c in APPEARANCE


def fit_evidence(df: pd.DataFrame, cols, k, C) -> dict:
    """Fit all evidence families on twin rows (needs df.artifact and df.origin)."""
    ev = {}
    for name, kinds in EVIDENCE.items():
        m = df.artifact.isin(kinds) | (df.origin == "sample")
        y = df.artifact[m].isin(kinds).to_numpy().astype(int)
        use = [c for c in cols if not (FIX and name == "beam" and is_appearance(c))]
        ev[name] = EvidenceScore(k, C).fit(df.loc[m, use], y)
    return ev


def score_evidence(ev: dict, df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({f"ev_{n}": e.score(df[e.prep.cols]) for n, e in ev.items()}, index=df.index)


def oof_evidence(df, cols, k, C, folds=5, seed=0) -> pd.DataFrame:
    """Out-of-fold evidence scores on the training rows (for fitting the stages without leakage)."""
    out = pd.DataFrame(index=df.index, columns=[f"ev_{n}" for n in EVIDENCE], dtype=float)
    strat = df.artifact.fillna("sample").where(df.origin != "sample", "sample")
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    # stratify on artifact kind where possible, falling back to origin for rare kinds
    s = strat.where(strat.map(strat.value_counts()) >= folds, df.origin)
    for tr, te in skf.split(df, s):
        ev = fit_evidence(df.iloc[tr], cols, k, C)
        out.iloc[te] = score_evidence(ev, df.iloc[te]).to_numpy()
    return out


def meta_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Metadata described physically: MOF (radiolysis-sensitive), graphene above the knock-on
    threshold (~86 kV), log dose rate for apoferritin. Nothing else from metadata is used."""
    g = df.specimen.map(GROUP)
    extra = {"crystal": (g == "crystal").astype(float)} if FIX else {}
    return pd.DataFrame({
        **extra,
        "mof": (g == "mof").astype(float),
        "gr_above_knockon": ((g == "gr") & (df.M_kV > 86)).astype(float),
        "bio_logdose": np.where(g == "bio", np.log(df.M_dose_rate), 0.0),
        "bio": (g == "bio").astype(float),
    }, index=df.index)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class ThreeStage:
    def __init__(self, k=5, C=0.3, C_stage=1.0, use_meta=True):
        self.k, self.C, self.C_stage, self.use_meta = k, C, C_stage, use_meta

    def fit(self, df: pd.DataFrame, cols, oof=None, extra: pd.DataFrame | None = None):
        """df: twin rows (artifact kinds known) - used for the evidence scores and the stages.
        extra: rows with only an origin label (real dev) - used for the stages only, scored with
        the evidence models fitted on df, so their scores are out-of-sample by construction."""
        self.cols = cols
        oof = oof_evidence(df, cols, self.k, self.C) if oof is None else oof
        self.ev = fit_evidence(df, cols, self.k, self.C)
        if extra is not None and len(extra):
            oof = pd.concat([oof, score_evidence(self.ev, extra)], ignore_index=True)
            df = pd.concat([df, extra], ignore_index=True)
        beam = (df.origin == "beam").to_numpy().astype(int)
        E = oof.to_numpy(float)
        self.s1 = LogisticRegression(C=self.C_stage, max_iter=2000).fit(E, beam)
        self.base_logit = logit(beam.mean())
        self.prior = LogisticRegression(C=10.0, max_iter=2000).fit(meta_frame(df), beam)
        nb = beam == 0
        instr = (df.origin[nb] == "instrument").to_numpy().astype(int)
        self.s2 = LogisticRegression(C=self.C_stage, class_weight="balanced", max_iter=2000)
        self.s2.fit(oof.loc[nb, [f"ev_{n}" for n in INSTR_EV]].to_numpy(float), instr)
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        E = score_evidence(self.ev, df)
        img = self.s1.decision_function(E.to_numpy(float))
        if self.use_meta:
            # posterior odds = (image odds / training base odds) x metadata prior odds
            lr_img = img - self.base_logit
            if BIO_PRIOR_ONLY:
                # proposed fix 5: the twin shows the image beam evidence cannot separate apoferritin
                # beam from non-beam, so for apoferritin the beam decision rests on the prior alone
                lr_img = np.where(df.specimen.to_numpy() == "bio", 0.0, lr_img)
            post = lr_img + self.prior.decision_function(meta_frame(df))
        else:
            post = img
        p_beam = 1 / (1 + np.exp(-post))
        p_instr_nb = self.s2.predict_proba(E[[f"ev_{n}" for n in INSTR_EV]].to_numpy(float))[:, 1]
        P = pd.DataFrame({"sample": (1 - p_beam) * (1 - p_instr_nb),
                          "instrument": (1 - p_beam) * p_instr_nb,
                          "beam": p_beam}, index=df.index)
        return pd.concat([P, E, pd.DataFrame({"p_instr_given_notbeam": p_instr_nb,
                                              "beam_logodds_image": img - self.base_logit,
                                              "beam_logodds_prior": self.prior.decision_function(meta_frame(df))},
                                             index=df.index)], axis=1)


class Flat:
    """One multinomial logistic over the evidence scores (+ metadata features if use_meta)."""

    def __init__(self, k=5, C=0.3, C_stage=1.0, use_meta=True):
        self.k, self.C, self.C_stage, self.use_meta = k, C, C_stage, use_meta

    def _X(self, E, df):
        return pd.concat([E, meta_frame(df)], axis=1) if self.use_meta else E

    def fit(self, df, cols, oof=None):
        oof = oof_evidence(df, cols, self.k, self.C) if oof is None else oof
        self.ev = fit_evidence(df, cols, self.k, self.C)
        self.lr = LogisticRegression(C=self.C_stage, class_weight="balanced", max_iter=5000)
        self.lr.fit(self._X(oof, df).to_numpy(float), df.origin.to_numpy())
        return self

    def predict_proba(self, df):
        E = score_evidence(self.ev, df)
        p = self.lr.predict_proba(self._X(E, df).to_numpy(float))
        P = pd.DataFrame(p, columns=self.lr.classes_, index=df.index)[list(ORIGINS)]
        return pd.concat([P, E], axis=1)


def predict_label(P: pd.DataFrame) -> pd.Series:
    return P[list(ORIGINS)].idxmax(axis=1)
