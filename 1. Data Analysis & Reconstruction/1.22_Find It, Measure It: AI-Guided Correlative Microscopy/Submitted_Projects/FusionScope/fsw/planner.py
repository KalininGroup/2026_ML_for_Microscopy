"""Natural-language request -> target definition -> measurement plan.

The planner is evaluated by *replay*: the slow measurements (EDS spectra,
AFM windows) exist in the dataset but are hidden from the policy and only
revealed when the policy pays for them.  Policies are compared at equal
acquisition-time budgets (seconds, taken from the instrument metadata).

Proposed policy (``bayes``):
  * property models are Gaussian processes over position + survey features,
    refitted after every revealed measurement (relief prior from the survey
    BSD/SE proxy, chemistry learned from the spatial continuity of phases);
  * candidate value  = P(target | data) / expected cost-to-confirm,
    measuring the cheaper, more uncertain property first (EDS before AFM);
  * a spatial exclusion radius keeps the recommended ROIs distinct.

Baselines: random order, uniform grid order, SE-contrast-only ranking.  All
baselines use the same sensible operator rule (cheap EDS first, AFM only if
the chemistry passes) so differences come from *where* they look.

Fair comparison (``compare_policies``): every policy is replayed over the
same set of paired noise realisations (seed s gives every policy the same
noisy value for the same measurement), and policy differences are reported
as paired per-seed differences with a bootstrap 95% interval.  Target
thresholds are set on a separate calibration half of the field
(``calibration_split``); the replay runs on the other half only.  Both
halves take each role once (``calibration_folds``) and the folds are pooled
(``merge_folds``), so every window is scored with thresholds it did not set.

A policy may also *skip* a property (``skip``): the survey decides it at zero
cost (e.g. SE segmentation instead of an EDS spectrum).  Such a policy can
confirm false targets, so false confirmations are counted too.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

warnings.filterwarnings("ignore", module="sklearn")


# ------------------------------------------------------------------ parsing
ELEMENTS = ["Cu", "Zn", "Nb", "Sn", "Ta", "C", "N", "O", "Al", "Si"]


def parse_query(text: str) -> dict:
    t = text.lower()
    q = {"text": text, "element": None, "element_direction": None, "relief": None, "mechanical": None,
         "feature": None, "measurement": None, "n": None}
    for el in ELEMENTS:
        if re.search(rf"\b{el.lower()}[- ]?(rich|poor|depleted|deficient)", t) or re.search(rf"\b{el.lower()}\b", t):
            q["element"] = el
            m = re.search(rf"\b{el.lower()}[- ]?(rich|poor|depleted|deficient)", t)
            q["element_direction"] = "low" if (m and m.group(1) != "rich") else "high"
            break
    if re.search(r"relief|rough|topograph|bump|pit|step|scratch|height", t):
        q["relief"] = "low" if re.search(r"\bflat|smooth\b", t) else "high"
    if re.search(r"\bflat|smooth\b", t) and q["relief"] is None:
        q["relief"] = "low"
    if re.search(r"stiff|hard|rigid", t):
        q["mechanical"] = "high"
    elif re.search(r"soft|compliant", t):
        q["mechanical"] = "low"
    for f in ("boundary", "interface", "inclusion", "domain", "filament", "particle", "scratch"):
        if f in t:
            q["feature"] = f
            break
    if "roughness" in t or "afm" in t or "height" in t:
        q["measurement"] = "AFM roughness"
    elif "composition" in t or "eds" in t or "spectrum" in t:
        q["measurement"] = "EDS"
    elif "stiff" in t or "modulus" in t or "mechanical" in t:
        q["measurement"] = "AFM/FIRE mechanical map"
    m = re.search(r"\b(top|best|first)\s+(\d+)", t)
    if m:
        q["n"] = int(m.group(2))
    return q


# --------------------------------------------------------------- candidates
@dataclass
class CandidateSet:
    xy_um: np.ndarray            # (n,2) window centres, stage µm
    size_um: float               # window edge length
    survey: np.ndarray           # (n,f) survey-only features (always visible)
    survey_names: list
    hidden: dict                 # prop -> (n,) true value (revealed on measurement)
    hidden_noise: dict           # prop -> measurement s.d. when revealed
    cost_s: dict                 # prop -> seconds per measurement
    thresholds: dict             # prop -> (direction, threshold)
    se_contrast: np.ndarray      # (n,) SE-only ranking score for the baseline
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.xy_um)

    def is_target(self, i):
        ok = True
        for p, (direc, thr) in self.thresholds.items():
            v = self.hidden[p][i]
            ok &= (v >= thr) if direc == "high" else (v <= thr)
        return bool(ok)

    def passes(self, p, v):
        direc, thr = self.thresholds[p]
        return (v >= thr) if direc == "high" else (v <= thr)


# -------------------------------------------------------------- GP surrogate
class PropertyModel:
    def __init__(self, cs: CandidateSet, prop: str, use_xy=True, prior_score=None):
        self.cs, self.prop, self.use_xy = cs, prop, use_xy
        X = cs.survey.copy()
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        if use_xy:
            xy = (cs.xy_um - cs.xy_um.mean(0)) / (cs.xy_um.std(0).mean() + 1e-9)
            X = np.c_[xy * 1.0, X]
        self.X = X
        self.prior_score = prior_score  # optional (n,) survey proxy in [0,1] = prior P(pass)
        self.obs_i, self.obs_v = [], []

    def add(self, i, v):
        self.obs_i.append(i)
        self.obs_v.append(v)

    def predict(self):
        n = self.cs.n
        direc, thr = self.cs.thresholds[self.prop]
        if len(self.obs_i) < 3:
            p = self.prior_score if self.prior_score is not None else np.full(n, 0.5)
            mu = np.full(n, np.nan)
            return p.copy(), mu, np.full(n, np.inf)
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
        y = np.array(self.obs_v)
        ym, ys = y.mean(), y.std() + 1e-9
        k = C(1.0, (1e-2, 1e2)) * RBF(np.ones(self.X.shape[1]), (0.05, 50)) + WhiteKernel(0.1, (1e-4, 1))
        gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=0, random_state=0)
        gp.fit(self.X[self.obs_i], (y - ym) / ys)
        mu, sd = gp.predict(self.X, return_std=True)
        mu = mu * ys + ym
        sd = np.sqrt((sd * ys) ** 2 + self.cs.hidden_noise[self.prop] ** 2)
        z = (mu - thr) / sd
        p = norm.cdf(z) if direc == "high" else norm.cdf(-z)
        if self.prior_score is not None and len(self.obs_i) < 8:
            a = len(self.obs_i) / 8.0
            p = a * p + (1 - a) * self.prior_score
        return p, mu, sd


# -------------------------------------------------------------------- replay
def calibration_split(xy_um, window_um, axis=0):
    """Split candidate windows into a calibration half and an evaluation half.

    Windows whose footprint crosses the split line are dropped from both, so
    no pixel is shared between the half used to set thresholds and the half
    used to score the policies.
    """
    c = xy_um[:, axis]
    mid = np.median(c)
    cal = np.flatnonzero(c + window_um / 2 <= mid)
    ev = np.flatnonzero(c - window_um / 2 >= mid)
    return cal, ev, float(mid)


def subset(cs, idx, thresholds=None):
    """Candidate set restricted to `idx` (thresholds may be replaced)."""
    idx = np.asarray(idx)
    return CandidateSet(xy_um=cs.xy_um[idx], size_um=cs.size_um, survey=cs.survey[idx], survey_names=cs.survey_names,
                        hidden={k: v[idx] for k, v in cs.hidden.items()}, hidden_noise=cs.hidden_noise,
                        cost_s=cs.cost_s, thresholds=thresholds or cs.thresholds, se_contrast=cs.se_contrast[idx],
                        meta=dict(cs.meta))


def draw_noise(cs, seed):
    """Measurement noise for every (property, candidate), shared by all policies for this seed."""
    rng = np.random.default_rng(100_000 + seed)
    return {p: rng.normal(0, cs.hidden_noise[p], cs.n) for p in sorted(cs.hidden)}


def replay(cs: CandidateSet, policy: str, budget_s: float, order_props=None, seed=0, priors=None,
           exclusion_um=None, refit_every=1, noise=None, skip=None):
    """Simulate sequential acquisition. Returns dict with trajectory.

    noise: pre-drawn {prop: (n,)} measurement errors (paired across policies).
    skip:  {prop: (n,) bool} survey decision used instead of measuring prop.
    """
    rng = np.random.default_rng(seed)
    noise = noise if noise is not None else draw_noise(cs, seed)
    skip = skip or {}
    props = order_props or sorted([p for p in cs.thresholds if p not in skip], key=lambda p: cs.cost_s[p])
    priors = priors or {}
    revealed = {p: {} for p in props}
    t = 0.0
    timeline = []  # (time, n_true_confirmed, n_confirmed)
    confirmed = []
    survey_fail = np.zeros(cs.n, bool)
    for p, dec in skip.items():
        survey_fail |= ~np.asarray(dec, bool)
    rejected = set(np.flatnonzero(survey_fail).tolist())
    excl = exclusion_um if exclusion_um is not None else cs.size_um * 0.75

    if policy == "random":
        order = list(rng.permutation(cs.n))
    elif policy == "grid":
        # uniform grid order: coarse-to-fine stride over the candidate lattice
        idx = np.lexsort((cs.xy_um[:, 0], cs.xy_um[:, 1]))
        order = []
        for stride in (4, 2, 1):
            for i in idx[::stride]:
                if i not in order:
                    order.append(i)
    elif policy == "se_only":
        order = list(np.argsort(-cs.se_contrast))
    else:
        order = None
    models = {p: PropertyModel(cs, p, prior_score=priors.get(p)) for p in props} if policy == "bayes" else None
    cache = None
    steps = 0

    def too_close(i):
        return any(np.hypot(*(cs.xy_um[i] - cs.xy_um[j])) < excl for j in confirmed)

    while t < budget_s:
        choice = None
        if policy == "bayes":
            if cache is None or steps % refit_every == 0:
                cache = {p: models[p].predict()[0] for p in props}
            P = np.where(survey_fail, 0.0, 1.0)
            for p in props:
                pp = cache[p].copy()
                for i, v in revealed[p].items():
                    pp[i] = 1.0 if cs.passes(p, v) else 0.0
                P *= pp
            best, bestval = None, -1
            for i in range(cs.n):
                if i in rejected or i in confirmed or too_close(i):
                    continue
                todo = [p for p in props if i not in revealed[p]]
                if not todo:
                    continue
                val = P[i] / sum(cs.cost_s[p] for p in todo)
                if val > bestval:
                    best, bestval = i, val
            if best is None:
                break
            todo = [p for p in props if best not in revealed[p]]
            # measure the property most likely to *fail* per unit cost first
            fail = [(1 - cache[p][best]) / cs.cost_s[p] for p in todo]
            choice = (best, todo[int(np.argmax(fail))])
        else:
            for i in order:
                if i in rejected or i in confirmed or too_close(i):
                    continue
                todo = [p for p in props if i not in revealed[p]]
                if todo:
                    choice = (i, todo[0])
                    break
            if choice is None:
                break
        i, p = choice
        if t + cs.cost_s[p] > budget_s:
            break
        t += cs.cost_s[p]
        v = cs.hidden[p][i] + noise[p][i]
        revealed[p][i] = v
        if models is not None:
            models[p].add(i, v)
        steps += 1
        if not cs.passes(p, v):
            rejected.add(i)
        elif all(i in revealed[q] for q in props):
            confirmed.append(i)
        timeline.append((t, sum(cs.is_target(j) for j in confirmed), len(confirmed)))
    true_conf = [j for j in confirmed if cs.is_target(j)]
    return {"policy": policy, "time_s": t, "confirmed": confirmed, "true_confirmed": true_conf,
            "timeline": np.array(timeline).reshape(-1, 3), "revealed": revealed,
            "final_P": (np.prod([models[p].predict()[0] for p in props], 0) * np.where(survey_fail, 0, 1)
                        if models else None)}


def _curve(tl, budgets, col):
    return [int(tl[tl[:, 0] <= b, col].max()) if (tl[:, 0] <= b).any() else 0 for b in budgets]


def compare_policies(cs, budgets, priors=None, n_seeds=20, policies=("bayes", "se_only", "grid", "random"),
                     variants=None, reference="bayes"):
    """Replay every policy over the same `n_seeds` paired noise realisations.

    variants: {name: dict(policy=..., skip=..., priors=...)} extra policies.
    Returns per-policy curves (true and all confirmations), normalised AUC
    per seed, and paired AUC differences vs `reference` with bootstrap CI.
    """
    specs = {p: {"policy": p, "priors": priors if p == "bayes" else None} for p in policies}
    for k, v in (variants or {}).items():
        specs[k] = {"policy": v["policy"], "priors": v.get("priors", priors), "skip": v.get("skip")}
    B = max(budgets)
    span = budgets[-1] - budgets[0]
    out = {k: {"true": [], "all": [], "auc": [], "runs": []} for k in specs}
    for s in range(n_seeds):
        nz = draw_noise(cs, s)
        for k, sp in specs.items():
            r = replay(cs, sp["policy"], B, seed=s, priors=sp["priors"], noise=nz, skip=sp.get("skip"))
            ct, ca = _curve(r["timeline"], budgets, 1), _curve(r["timeline"], budgets, 2)
            out[k]["true"].append(ct)
            out[k]["all"].append(ca)
            out[k]["auc"].append(float(np.trapz(ct, budgets) / span))
            if s == 0:
                out[k]["runs"].append(r)
    rng = np.random.default_rng(0)
    for k, v in out.items():
        v["true"], v["all"], v["auc"] = np.array(v["true"]), np.array(v["all"]), np.array(v["auc"])
        v["mean"] = v["true"].mean(0).tolist()
        v["sd"] = v["true"].std(0).tolist()
    for k, v in out.items():
        if k == reference:
            continue
        d = out[reference]["auc"] - v["auc"]
        boots = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        v["paired_auc_diff_vs_" + reference] = {"mean": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)),
                                                                                  float(np.percentile(boots, 97.5))],
                                                "frac_seeds_reference_better": float((d > 0).mean()),
                                                "frac_ties": float((d == 0).mean())}
    return out


def calibration_folds(xy_um, window_um, axis=0):
    """Two cross-fitting folds: (calibration idx, evaluation idx) = (left, right) and (right, left)."""
    cal, ev, mid = calibration_split(xy_um, window_um, axis)
    return [(cal, ev), (ev, cal)], mid


def merge_folds(outs, reference="bayes"):
    """Pool per-seed results of several cross-fitting folds and recompute paired differences."""
    merged = {}
    for k in outs[0]:
        merged[k] = {"true": np.concatenate([o[k]["true"] for o in outs]),
                     "all": np.concatenate([o[k]["all"] for o in outs]),
                     "auc": np.concatenate([o[k]["auc"] for o in outs]),
                     "runs": outs[0][k]["runs"]}
        merged[k]["mean"] = merged[k]["true"].mean(0).tolist()
        merged[k]["sd"] = merged[k]["true"].std(0).tolist()
    rng = np.random.default_rng(0)
    for k, v in merged.items():
        if k == reference:
            continue
        d = merged[reference]["auc"] - v["auc"]
        boots = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        v["paired_auc_diff_vs_" + reference] = {"mean": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)),
                                                                                  float(np.percentile(boots, 97.5))],
                                                "frac_seeds_reference_better": float((d > 0).mean()),
                                                "frac_ties": float((d == 0).mean())}
    return merged


def summarise(out, budgets, n_targets_total, reference="bayes"):
    rows = {}
    for pol, v in out.items():
        row = {f"{int(b)}s": round(m, 2) for b, m in zip(budgets, v["mean"]) if b in (budgets[len(budgets) // 3],
                                                                                    budgets[2 * len(budgets) // 3],
                                                                                    budgets[-1])}
        row["auc_norm_mean"] = float(v["auc"].mean())
        row["auc_norm_sd"] = float(v["auc"].std())
        row["false_confirmations_at_max_budget"] = float((v["all"][:, -1] - v["true"][:, -1]).mean())
        row["confirmations_at_max_budget"] = float(v["all"][:, -1].mean())
        key = "paired_auc_diff_vs_" + reference
        if key in v:
            row[key] = v[key]
        rows[pol] = row
    rows["_n_targets_in_evaluation_halves"] = int(n_targets_total)
    rows["_n_replays_per_policy (seeds x folds)"] = int(len(next(iter(out.values()))["auc"]))
    return rows
