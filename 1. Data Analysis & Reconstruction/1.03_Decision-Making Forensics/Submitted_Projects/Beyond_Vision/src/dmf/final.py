"""Final (LOCKED) evaluation: stored predictors, their predictions, scoring and contrasts.

Protocol: docs/FINAL_EVAL_PROTOCOL.md. Everything here is label-free except ``tables``,
which receives the labels as an argument (real ones from ``scripts/run_locked_eval.py``
after the final freeze, simulated or mock ones everywhere else).

This is a separate module so that the source files listed in the gpt0/gpt1 freeze record
stay byte-identical after that freeze.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom, rankdata

from . import choice, dataset, evaluate, features, io, protocol, transfer

CHANCE = 1.0 / 20
UNIFORM = "uniform"  # pseudo-predictor: log score log(1/20), rank 0.5
MEAN_BASELINE = "baseline/mean-max"  # the official notebook's example reward: argmax of the raw patch mean


def designs(set_name: str, names, steps) -> dict[str, np.ndarray]:
    """The three representations of one collection's candidates at the given steps. Label-free."""
    patches = dataset.load_candidate_sets()[set_name].patches[np.asarray(steps)]
    raw = features.feature_matrix(features.content_features(patches), names)
    disp = features.feature_matrix(features.content_features(features.display_patches(patches)), names)
    return transfer.stack_representations(raw, disp)


def subset_model(coef, scaler: choice.Standardiser, rep: str, lam: float, keep) -> dict:
    """A logit model on a subset of one representation's columns (ablation comparators)."""
    cols = transfer.columns(rep, list(keep))
    coef = np.asarray(coef)
    assert coef.shape == (len(cols),) == scaler.mean.shape
    return {"kind": "logit", "representation": rep, "lam": lam, "columns": cols,
            "mean": scaler.mean.tolist(), "scale": scaler.scale.tolist(), "coef": coef.tolist()}


def rule_model(feature: str, direction: str) -> dict:
    """"Pick the candidate with the largest / smallest raw value of one feature"."""
    assert direction in ("max", "min")
    return {"kind": "rule", "representation": "raw", "feature": feature, "direction": direction}


def is_probabilistic(model: dict) -> bool:
    return model.get("kind", "logit") == "logit"


def predict(model: dict, design: dict[str, np.ndarray], names) -> np.ndarray:
    """Scores (T, C): log choice probabilities for a logit model, an ordering score for a rule.

    Columns are located by name in the full design, so a model can never be applied to
    columns in a different order from the one it was fitted with.
    """
    full = transfer.columns(model["representation"], names)
    if model.get("kind") == "rule":
        value = design["raw"][..., full.index(f"raw:{model['feature']}")]
        return value if model["direction"] == "max" else -value
    idx = [full.index(c) for c in model["columns"]]
    z = (design[model["representation"]][..., idx] - np.array(model["mean"])) / np.array(model["scale"])
    u = z @ np.array(model["coef"])
    return u - logsumexp(u, axis=-1, keepdims=True)


def all_predictors(record: dict) -> dict[str, dict]:
    """Every stored predictor of a final record by key, with pointers resolved."""
    out = {k: transfer.resolve(record["models"], k) for k in record["models"]}
    out.update(record["comparators"])
    return out


def check_comparators(record: dict) -> None:
    """Structural check of the comparator predictors (the main models are checked by dmf.protocol)."""
    names = record["feature_names"]
    for key, m in record["comparators"].items():
        if key in record["models"]:
            raise ValueError(f"comparator {key} shadows a model")
        full = transfer.columns(m["representation"], names)
        if m["kind"] == "rule":
            ok = f"raw:{m['feature']}" in full and m["direction"] in ("max", "min")
        else:
            arrays = [np.asarray(m[k], dtype=float) for k in ("mean", "scale", "coef")]
            positions = [full.index(c) for c in m["columns"]] if set(m["columns"]) <= set(full) else None
            ok = (positions is not None and positions == sorted(positions) and len(set(positions)) == len(positions)
                  and all(a.shape == (len(m["columns"]),) and np.isfinite(a).all() for a in arrays) and (arrays[1] > 0).all())
        if not ok:
            raise ValueError(f"comparator {key} is malformed")


def needed_keys(record: dict) -> dict[str, list[str]]:
    """The predictors the analysis applies to each candidate collection."""
    spec = record["analysis"]
    out = {}
    for s in ("A", "B"):
        keys = {k for t, row in spec["rows"].items() if dataset.SET_OF_TRACE[t] == s for k in row}
        keys |= {k for c in spec["contrasts"] for t, a, b in c["terms"] if dataset.SET_OF_TRACE[t] == s for k in (a, b)}
        out[s] = sorted(keys - {UNIFORM})
    return out


def check_predictions(record: dict, predictions: dict, n_steps: int) -> dict:
    """Completeness of stored predictions: exact key sets, shapes, finite values. Returns tie counts.

    Raises ValueError on any defect. Run before any label is read: a NaN would otherwise pass
    a "largest difference" comparison unnoticed.
    """
    needed, ties = needed_keys(record), 0
    if set(predictions) != set(needed):
        raise ValueError(f"predictions cover collections {sorted(predictions)}, expected {sorted(needed)}")
    for s, keys in needed.items():
        if sorted(predictions[s]) != keys:
            raise ValueError(f"collection {s}: stored predictors differ from the analysis specification")
        for k in keys:
            v = np.asarray(predictions[s][k], dtype=float)
            if v.shape != (n_steps, io.N_CAND) or not np.isfinite(v).all():
                raise ValueError(f"prediction {k} on collection {s}: wrong shape {v.shape} or non-finite values")
            ties += int(sum(len(np.unique(row)) < io.N_CAND for row in v))
    return {"steps_with_an_exact_tie": ties}


def check_record_structure(record: dict, schema: str) -> None:
    """The structural part of dmf.protocol.verify, applied to a record in memory (before it is written)."""
    missing = [k for k in protocol._REQUIRED if k not in record]
    if missing or record["schema"] != schema:
        raise ValueError(f"record lacks {missing} or has schema {record.get('schema')!r}")
    protocol._check_models(record)
    check_comparators(record)
    spec, predictors = record["analysis"], all_predictors(record)
    unknown = [k for keys in needed_keys(record).values() for k in keys if k not in predictors]
    if unknown:
        raise ValueError(f"the analysis names predictors that are not stored: {sorted(set(unknown))}")
    for trace, key in spec["primary_endpoints"].items():
        if key not in spec["rows"][trace] or not is_probabilistic(predictors[key]):
            raise ValueError(f"primary endpoint of {trace} is not a probabilistic row of that trace")
    for c in spec["contrasts"]:
        if c["status"] == "confirmatory" and (c.get("family") not in spec["families"] or c.get("expected_sign") not in (1, -1)):
            raise ValueError(f"confirmatory contrast {c['id']} lacks a family or a direction")
        if c["metric"] == "logp" and any(k != UNIFORM and not is_probabilistic(predictors[k]) for t, a, b in c["terms"] for k in (a, b)):
            raise ValueError(f"contrast {c['id']} asks for the log score of a rule")


def step_scores(pred: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-step scores of one predictor. Top-k uses a stable sort: an exact tie goes to the lower list index."""
    order = np.argsort(-pred, axis=-1, kind="stable")                       # (T, C), best first
    place = np.argmax(order == y[:, None], axis=-1)                         # 0 = the predictor's first choice
    rank = ((rankdata(pred, axis=-1) - 1) / (pred.shape[-1] - 1))[np.arange(len(y)), y]   # tie-averaged, 1 = favourite
    return {"top1": (place == 0).astype(float), "top3": (place < 3).astype(float), "rank": rank,
            "place": place, "order": order, "logp": pred[np.arange(len(y)), y]}


def exact_uniform_rank_p(pred: np.ndarray, y: np.ndarray) -> dict | None:
    """Exact test of "the chosen candidates' ranks are uniform" for one predictor (sensitivity check).

    If choices were unrelated to the predictor and its scores have no ties, the rank position of the
    chosen candidate at each step is uniform on 0..C-1 and steps are independent, so the sum of positions
    has an exactly computable distribution (C-fold discrete uniform convolved T times). Returns the
    two-sided and both one-sided p-values, or None if a step has tied scores.
    """
    n_steps, n_cand = pred.shape
    if any(len(np.unique(row)) < n_cand for row in pred):
        return None
    position = (rankdata(pred, axis=-1) - 1)[np.arange(n_steps), y].astype(int)         # 0 = least favoured
    dist = np.ones(1)
    for _ in range(n_steps):
        dist = np.convolve(dist, np.full(n_cand, 1.0 / n_cand))
    total, centre = int(position.sum()), n_steps * (n_cand - 1) / 2
    support = np.arange(len(dist))
    return {"sum_of_rank_positions": total, "expected_under_uniform": centre,
            "p_two_sided": float(dist[np.abs(support - centre) >= abs(total - centre) - 1e-9].sum()),
            "p_ranked_low": float(dist[support <= total].sum()), "p_ranked_high": float(dist[support >= total].sum())}


def binomial_p(hits: int, n: int, p0: float = CHANCE) -> float:
    """One-sided exact p-value: P(X >= hits) for X ~ Binomial(n, p0)."""
    return float(binom.sf(hits - 1, n, p0))


def _reading(lo: float, hi: float, mean: float, expected_sign: int) -> str:
    if (lo > 0 and expected_sign > 0) or (hi < 0 and expected_sign < 0):
        return "confirmed on held-out decisions"
    if (lo > 0 and expected_sign < 0) or (hi < 0 and expected_sign > 0):
        return "reversed on held-out decisions"
    return "direction consistent with DEV, not confirmed" if mean * expected_sign > 0 else "not consistent with DEV, inconclusive"


def tables(record: dict, predictions: dict, labels: dict[str, np.ndarray], n_boot: int, seed: int) -> dict:
    """Every table of the final report, from stored predictions and the given labels.

    predictions : {collection: {predictor key: (T, C) scores}};  labels : {trace: (T,) choices}.
    The analysis (rows, endpoints, contrasts and their families) is read from the record.
    """
    spec, predictors = record["analysis"], all_predictors(record)
    cache: dict[tuple, dict] = {}

    def scores(trace: str, key: str) -> dict:
        if (trace, key) not in cache:
            y = labels[trace]
            if key == UNIFORM:
                cache[trace, key] = {"logp": np.full(len(y), evaluate.UNIFORM_LOGP), "rank": np.full(len(y), 0.5)}
            else:
                s = step_scores(np.asarray(predictions[dataset.SET_OF_TRACE[trace]][key]), y)
                if not is_probabilistic(predictors[key]):
                    del s["logp"]                                   # a rule has no probabilities
                cache[trace, key] = s
        return cache[trace, key]

    def ci(values, level=0.95):
        mean, lo, hi = evaluate.bootstrap_mean_ci(values, n_boot, seed, level)
        return {"mean": mean, "ci": [lo, hi], "level": level}

    rows = {}
    for trace, keys in spec["rows"].items():
        rows[trace] = {}
        for key in keys:
            s, n = scores(trace, key), len(labels[trace])
            hits = int(s["top1"].sum())
            row = {"top1_hits": hits, "n": n, "top1": hits / n, "top1_wilson95": list(evaluate.wilson_interval(hits, n)),
                   "top1_p_vs_chance": binomial_p(hits, n), "top3_hits": int(s["top3"].sum()),
                   "rank_minus_half": ci(s["rank"] - 0.5)}
            if "logp" in s:
                logp = predictions[dataset.SET_OF_TRACE[trace]][key]
                row["logp_minus_uniform"] = ci(s["logp"] - evaluate.UNIFORM_LOGP)
                row["implied_top1"] = float(np.exp(logp).max(-1).mean())
            rows[trace][key] = row

    families = {name: sum(1 for c in spec["contrasts"] if c.get("family") == name) for name in spec["families"]}
    families["primary"] = len(spec["primary_endpoints"])
    primary = {}
    for trace, key in spec["primary_endpoints"].items():
        row = rows[trace][key]
        alpha = 0.05 / families["primary"]
        primary[trace] = {"model": key, "top1_hits": row["top1_hits"], "n": row["n"], "top1_wilson95": row["top1_wilson95"],
                          "p_vs_chance": row["top1_p_vs_chance"], "family_alpha": alpha,
                          "reading": "predicted above chance on held-out decisions" if row["top1_p_vs_chance"] < alpha
                                     else "not distinguishable from chance on held-out decisions"}

    contrasts = {}
    for c in spec["contrasts"]:
        diff = np.mean([scores(t, a)[c["metric"]] - scores(t, b)[c["metric"]] for t, a, b in c["terms"]], axis=0)
        row = {"metric": c["metric"], "terms": c["terms"], "status": c["status"], "nominal": ci(diff)}
        if c["status"] == "confirmatory":
            row["family"] = ci(diff, 1 - 0.05 / families[c["family"]])
            row["expected_sign"] = c["expected_sign"]
            row["reading"] = _reading(*row["family"]["ci"], row["family"]["mean"], c["expected_sign"])
        if c["metric"] == "rank" and len(c["terms"]) == 1 and c["terms"][0][2] == UNIFORM:
            t, a, _ = c["terms"][0]                                 # sensitivity only; never changes a reading
            row["exact_uniform_rank_test"] = exact_uniform_rank_p(
                np.asarray(predictions[dataset.SET_OF_TRACE[t]][a]), labels[t])
        contrasts[c["id"]] = row
    return {"primary_endpoints": primary, "contrasts": contrasts, "rows": rows}


def per_step(record: dict, predictions: dict, labels: dict[str, np.ndarray], steps) -> dict:
    """Step-by-step choices and predictions for every row of the report.

    Everything a figure of "what was chosen against what was predicted" needs, so that the labels
    never have to be read again after the single evaluation. Contains the labels of the given steps.
    """
    predictors, out = all_predictors(record), {}
    for trace, keys in record["analysis"]["rows"].items():
        y = np.asarray(labels[trace])
        block = {"steps": [int(t) for t in steps], "selected": y.tolist(), "predictors": {}}
        for key in keys:
            s = step_scores(np.asarray(predictions[dataset.SET_OF_TRACE[trace]][key]), y)
            row = {"top1": s["order"][:, 0].tolist(), "top3": s["order"][:, :3].tolist(),
                   "place_of_selected": s["place"].tolist(), "rank_of_selected": s["rank"].tolist()}
            if is_probabilistic(predictors[key]):
                row["logp_of_selected"] = s["logp"].tolist()
            block["predictors"][key] = row
        out[trace] = block
    return out
