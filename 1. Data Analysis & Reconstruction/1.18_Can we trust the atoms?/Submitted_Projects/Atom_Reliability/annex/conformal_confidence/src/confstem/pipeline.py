"""Pipeline: features -> regresion logistica -> calibracion conformal.

Todo el ajuste ocurre en escenas de desarrollo del conjunto SINTETICO
(con grupos/escenas separados entre train/validacion/calibracion/test).
Nunca se tocan las imagenes experimentales aqui.

El modelo de confianza es deliberadamente pequeño: regresion logistica con
L2 sobre ~11 features, implementada con scipy (sin sklearn) para que el
Colab lo corra tal cual.
"""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .conformal import risk_coverage_curve
from .features import FEATURE_KEYS, feature_vector, image_features

F1_FAILURE = 0.8  # umbral de fallo declarado en evaluation.md


# ----------------------------------------------------------------- datos
def load_dataset(prepared_dir):
    """Carga manifest + npz del formato preparado del starter."""
    from atoms_challenge.data import read_manifest, read_sample

    prepared_dir = Path(prepared_dir)
    rows = read_manifest(prepared_dir)
    samples = []
    for row in rows:
        image, xy = read_sample(prepared_dir, row)
        samples.append({"row": row, "image": np.asarray(image, float), "xy": xy})
    return samples


def split_by_group(samples, fractions=(0.5, 0.2, 0.2, 0.1), seed=0):
    """Divide por group_id (escenas), nunca por variante de ruido.

    Devuelve dict split -> listado de muestras.
    """
    groups = sorted({s["row"]["group_id"] for s in samples})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_train = max(1, int(round(fractions[0] * n)))
    n_val = max(1, int(round(fractions[1] * n)))
    n_cal = max(1, int(round(fractions[2] * n)))
    buckets = {
        "train": groups[:n_train],
        "val": groups[n_train : n_train + n_val],
        "calibration": groups[n_train + n_val : n_train + n_val + n_cal],
        "test": groups[n_train + n_val + n_cal :],
    }
    out = {k: [] for k in buckets}
    for s in samples:
        for k, gl in buckets.items():
            if s["row"]["group_id"] in gl:
                out[k].append(s)
                break
    return out


# ------------------------------------------------------- labels y metricas
def image_f1(predicted_xy, reference_xy, tolerance=2.0):
    """F1 de la imagen con matching uno-a-uno (misma regla que el starter)."""
    from atoms_challenge.metrics import match_coordinates

    matched, _ = match_coordinates(predicted_xy, reference_xy, tolerance=tolerance)
    tp = len(matched)
    fp = len(predicted_xy) - tp
    fn = len(reference_xy) - tp
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom else 1.0


def auroc(scores, positives):
    """AUROC sin sklearn (rango medio de Mann-Whitney)."""
    scores = np.asarray(scores, float)
    positives = np.asarray(positives, bool)
    n_pos = int(positives.sum())
    n_neg = len(positives) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(np.argsort(scores, kind="mergesort"), kind="mergesort")
    ranks = order.astype(float) + 1.0
    # Rango promedio para empates.
    for v in np.unique(scores):
        mask = scores == v
        ranks[mask] = ranks[mask].mean()
    rank_sum_pos = ranks[positives].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# ------------------------------------------------------------ modelo
def _sigmoid(z):
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1.0 + np.exp(-np.abs(z))))


def fit_logistic(X, y, l2=1.0):
    """Regresion logistica con L2 via scipy (estandarizando features)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Xs = (X - mu) / sd
    Xd = np.column_stack([np.ones(len(Xs)), Xs])

    def loss(w):
        p = _sigmoid(Xd @ w)
        eps = 1e-12
        ll = -(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).mean()
        reg = l2 * (w[1:] ** 2).sum() / 2
        return ll + reg

    def grad(w):
        p = _sigmoid(Xd @ w)
        g = Xd.T @ (p - y) / len(y)
        g[1:] += l2 * w[1:]
        return g

    w0 = np.zeros(Xd.shape[1])
    res = minimize(loss, w0, jac=grad, method="L-BFGS-B", options={"maxiter": 500})
    return {"w": res.x.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "ok": bool(res.success)}


def score(model, X):
    X = np.asarray(X, float)
    Xs = (X - np.array(model["mu"])) / np.array(model["sd"])
    Xd = np.column_stack([np.ones(len(Xs)), Xs])
    return _sigmoid(Xd @ np.array(model["w"]))


# ------------------------------------------------------------ orquestacion
def build_features(samples, predict=None, seed=0):
    """Features + F1 + baseline image_confidence por imagen."""
    from atoms_challenge.baseline import predict as baseline_predict

    predict = predict or baseline_predict
    records = []
    for s in samples:
        out = predict(s["image"])
        feats = image_features(s["image"], predict=predict, seed=seed)
        f1 = image_f1(out["xy"], s["xy"])
        records.append(
            {
                "image_id": s["row"]["image_id"],
                "group_id": s["row"]["group_id"],
                "split_hint": s["row"].get("split", ""),
                "noise_level": s["row"].get("noise_level", ""),
                "features": feats,
                "f1": f1,
                "failed": bool(f1 < F1_FAILURE),
                "baseline_image_confidence": float(out["image_confidence"]),
                "n_ref": int(len(s["xy"])),
            }
        )
    return records


def matrix(records):
    return np.array([feature_vector(r["features"]) for r in records])


def reliability(model, X):
    """Confianza = P(imagen NO fallida) = 1 - P(fallo) (mayor = mejor)."""
    return 1.0 - score(model, X)


def calibrate(records_val, records_cal, alphas=(0.1, 0.2), delta=0.05, min_accept_frac=0.1):
    """Calibracion conformal en dos cortes: candidatos en val, garantia en cal."""
    from .conformal import split_risk_control

    out = {}
    sv = np.array([r["score"] for r in records_val], float)
    fv = np.array([r["failed"] for r in records_val], bool)
    sc = np.array([r["score"] for r in records_cal], float)
    fc = np.array([r["failed"] for r in records_cal], bool)
    for alpha in alphas:
        out[float(alpha)] = split_risk_control(
            sv, fv, sc, fc, alpha, delta=delta, min_accept_frac=min_accept_frac
        )
    return out


def evaluate_confidence(records, key="score"):
    """Resumen de ranking de confianza sobre un conjunto."""
    scores = np.array([r[key] for r in records], float)
    failed = np.array([r["failed"] for r in records], bool)
    out = {"n": len(records), "n_failed": int(failed.sum()), "auroc": auroc(scores, ~failed)}
    cov, risk = risk_coverage_curve(scores, failed)
    out["risk_at_coverage"] = {
        str(int(round(c * 100))): float(risk[min(int(round(c * len(risk))) - 1, len(risk) - 1)])
        for c in (0.25, 0.5, 0.75, 1.0)
    }
    # Reliable yield con el umbral mas laxo (o el congelado si se pasa).
    return out


def save_config(path, model, calibration, meta):
    cfg = {
        "version": 1,
        "feature_keys": FEATURE_KEYS,
        "model": model,
        "calibration": calibration,
        "f1_failure_threshold": F1_FAILURE,
        "meta": meta,
    }
    Path(path).write_text(json.dumps(cfg, indent=2))
    return cfg


def load_config(path):
    return json.loads(Path(path).read_text())
