"""Shared-bottleneck nonlinear encoder, L-BFGS-B trainers, calibration, and pickle-free I/O."""
import math

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

try:
    from features import (
        EPS_BOUNDS,
        EPS_CENTER,
        EPS_SCALE,
        FEATURE_DIM,
        R_VALUES,
        THETA_BOUNDS,
        THETA_CENTER,
        THETA_SCALE,
        child_rng,
    )
except ImportError:
    from approaches.a4.features import (
        EPS_BOUNDS,
        EPS_CENTER,
        EPS_SCALE,
        FEATURE_DIM,
        R_VALUES,
        THETA_BOUNDS,
        THETA_CENTER,
        THETA_SCALE,
        child_rng,
    )

DEFAULT_PCA_DIM = 112
DEFAULT_HIDDEN_DIM = 128
DEFAULT_BOTTLENECK_DIM = 64
DEFAULT_LAMBDA_W = 3e-3
DEFAULT_LAMBDA_B = 1e-5
DEFAULT_ALPHA = 0.5
DEFAULT_MAXITER = 220


def fit_preprocessor(X_train, use_pca=True, pca_dim=DEFAULT_PCA_DIM):
    """Fit feature mean/std and optional sign-deterministic regularized SVD/PCA on unmodified training data."""
    X_train = np.asarray(X_train, dtype=np.float64)
    n, d = X_train.shape
    mu_x = X_train.mean(axis=0)
    sd_x = np.maximum(X_train.std(axis=0), 1e-3)
    X_std = (X_train - mu_x) / sd_x

    if use_pca:
        _, s, Vt = np.linalg.svd(X_std / math.sqrt(n), full_matrices=False)
        p = min(int(pca_dim), max(1, Vt.shape[0] - 1))
        Vt_p = Vt[:p].copy()
        # Deterministic SVD sign convention: largest-magnitude element per component is positive
        for j in range(p):
            if Vt_p[j, int(np.argmax(np.abs(Vt_p[j])))] < 0.0:
                Vt_p[j] *= -1.0
        s_p = s[:p]
        scale_z = np.sqrt(s_p * s_p + 0.02 * float(np.mean(s_p * s_p)))
        proj = Vt_p.T / scale_z[None, :]  # (D, P)
        raw_scale = 1.0
    else:
        proj = np.empty((d, 0), dtype=np.float64)
        raw_scale = 1.0 / math.sqrt(float(d) / float(DEFAULT_PCA_DIM))

    return {
        "mu_x": mu_x,
        "sd_x": sd_x,
        "use_pca": bool(use_pca),
        "proj": proj,
        "raw_scale": float(raw_scale),
        "d_in": int(proj.shape[1]) if use_pca else int(d),
    }


def transform_features(X, prep):
    """Apply frozen training preprocessor to (M, D) or (D,) feature matrix."""
    arr = np.asarray(X, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    X_std = (arr - prep["mu_x"]) / prep["sd_x"]
    if prep["use_pca"]:
        Z = X_std @ prep["proj"]
    else:
        Z = X_std * prep["raw_scale"]
    return Z[0] if single else Z


def _unpack_classifier(theta_vec, d_in, hidden_dim, bottleneck_dim, n_classes, has_aux):
    i = 0
    W0 = theta_vec[i : i + d_in * bottleneck_dim].reshape(d_in, bottleneck_dim)
    i += d_in * bottleneck_dim
    W1 = theta_vec[i : i + d_in * hidden_dim].reshape(d_in, hidden_dim)
    i += d_in * hidden_dim
    b1 = theta_vec[i : i + hidden_dim]
    i += hidden_dim
    W2 = theta_vec[i : i + hidden_dim * bottleneck_dim].reshape(hidden_dim, bottleneck_dim)
    i += hidden_dim * bottleneck_dim
    b2 = theta_vec[i : i + bottleneck_dim]
    i += bottleneck_dim
    Wy = theta_vec[i : i + bottleneck_dim * n_classes].reshape(bottleneck_dim, n_classes)
    i += bottleneck_dim * n_classes
    by = theta_vec[i : i + n_classes]
    i += n_classes
    Bu = theta_vec[i : i + bottleneck_dim * 3].reshape(bottleneck_dim, 3) if has_aux else None
    return W0, W1, b1, W2, b2, Wy, by, Bu


def _pack_arrays(*arrays):
    return np.concatenate([a.ravel() for a in arrays if a is not None])


def _init_classifier(seed, d_in, hidden_dim, bottleneck_dim, n_classes, has_aux):
    rng_main = child_rng(seed, "model_main", 0, 0)
    W0 = rng_main.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, bottleneck_dim))
    W1 = rng_main.normal(0.0, math.sqrt(2.0 / d_in), size=(d_in, hidden_dim))
    b1 = np.zeros(hidden_dim, dtype=np.float64)
    W2 = rng_main.normal(0.0, 0.5 / math.sqrt(hidden_dim), size=(hidden_dim, bottleneck_dim))
    b2 = np.zeros(bottleneck_dim, dtype=np.float64)
    Wy = rng_main.normal(0.0, 1.0 / math.sqrt(bottleneck_dim), size=(bottleneck_dim, n_classes))
    by = np.zeros(n_classes, dtype=np.float64)
    Bu = None
    if has_aux:
        rng_aux = child_rng(seed, "model_aux", 0, 0)
        Bu = rng_aux.normal(0.0, 1.0 / math.sqrt(bottleneck_dim), size=(bottleneck_dim, 3))
    return _pack_arrays(W0, W1, b1, W2, b2, Wy, by, Bu)


def _encode_forward(Z, W0, W1, b1, W2, b2):
    a1 = Z @ W1 + b1
    sig1 = expit(a1)
    u1 = a1 * sig1
    h = Z @ W0 + u1 @ W2 + b2
    return a1, sig1, u1, h


def _encode_backward(Z, a1, sig1, u1, dh, W2):
    dW0 = Z.T @ dh
    db2 = dh.sum(axis=0)
    dW2 = u1.T @ dh
    du1 = dh @ W2.T
    da1 = du1 * (sig1 * (1.0 + a1 * (1.0 - sig1)))
    dW1 = Z.T @ da1
    db1 = da1.sum(axis=0)
    return dW0, dW1, db1, dW2, db2


def _softmax_ce_and_grad(logits, y, weight):
    n = logits.shape[0]
    m = logits.max(axis=1, keepdims=True)
    shifted = logits - m
    exp_s = np.exp(shifted)
    sum_exp = exp_s.sum(axis=1, keepdims=True)
    log_probs = shifted - np.log(sum_exp)
    rows = np.arange(n)
    loss = -weight * float(np.mean(log_probs[rows, y]))
    probs = exp_s / sum_exp
    dlogits = probs
    dlogits[rows, y] -= 1.0
    dlogits *= weight / float(n)
    return loss, dlogits


def classifier_loss_and_grad(
    theta_vec,
    Z_orig,
    y,
    d_in,
    hidden_dim,
    bottleneck_dim,
    n_classes,
    lambda_w=DEFAULT_LAMBDA_W,
    lambda_b=DEFAULT_LAMBDA_B,
    Z_pert=None,
    U_std=None,
    alpha=0.0,
    has_aux=False,
):
    """Exact objective and analytic gradient for direct, augmented, and joint bottleneck classifiers."""
    W0, W1, b1, W2, b2, Wy, by, Bu = _unpack_classifier(
        theta_vec, d_in, hidden_dim, bottleneck_dim, n_classes, has_aux
    )
    n = Z_orig.shape[0]
    paired = Z_pert is not None
    w_view = 0.5 if paired else 1.0

    a1_o, sig1_o, u1_o, h_o = _encode_forward(Z_orig, W0, W1, b1, W2, b2)
    logits_o = h_o @ Wy + by
    loss, dlogits_o = _softmax_ce_and_grad(logits_o, y, w_view)
    dWy = h_o.T @ dlogits_o
    dby = dlogits_o.sum(axis=0)
    dh_o = dlogits_o @ Wy.T

    dBu = np.zeros_like(Bu) if has_aux else None

    if paired:
        a1_p, sig1_p, u1_p, h_p = _encode_forward(Z_pert, W0, W1, b1, W2, b2)
        logits_p = h_p @ Wy + by
        loss_p, dlogits_p = _softmax_ce_and_grad(logits_p, y, w_view)
        loss += loss_p
        dWy += h_p.T @ dlogits_p
        dby += dlogits_p.sum(axis=0)
        dh_p = dlogits_p @ Wy.T

        if has_aux and alpha > 0.0:
            diff_h = h_p - h_o
            u_hat = diff_h @ Bu
            err = u_hat - U_std
            loss += alpha * (1.0 / (6.0 * float(n))) * float(np.sum(err * err))
            du_hat = (alpha / (3.0 * float(n))) * err
            dBu = diff_h.T @ du_hat
            ddiff_h = du_hat @ Bu.T
            dh_p += ddiff_h
            dh_o -= ddiff_h

        dW0_p, dW1_p, db1_p, dW2_p, db2_p = _encode_backward(Z_pert, a1_p, sig1_p, u1_p, dh_p, W2)
    else:
        dW0_p = dW1_p = db1_p = dW2_p = db2_p = 0.0

    dW0_o, dW1_o, db1_o, dW2_o, db2_o = _encode_backward(Z_orig, a1_o, sig1_o, u1_o, dh_o, W2)
    dW0 = dW0_o + dW0_p
    dW1 = dW1_o + dW1_p
    db1 = db1_o + db1_p
    dW2 = dW2_o + dW2_p
    db2 = db2_o + db2_p

    # Regularization
    reg_w = (
        float(np.sum(W0 * W0))
        + float(np.sum(W1 * W1))
        + float(np.sum(W2 * W2))
        + float(np.sum(Wy * Wy))
    )
    reg_b = float(np.sum(b1 * b1)) + float(np.sum(b2 * b2)) + float(np.sum(by * by))
    dW0 += lambda_w * W0
    dW1 += lambda_w * W1
    dW2 += lambda_w * W2
    dWy += lambda_w * Wy
    db1 += lambda_b * b1
    db2 += lambda_b * b2
    dby += lambda_b * by

    if has_aux and alpha > 0.0:
        reg_w += float(np.sum(Bu * Bu))
        dBu += lambda_w * Bu

    loss += 0.5 * lambda_w * reg_w + 0.5 * lambda_b * reg_b
    grad = _pack_arrays(dW0, dW1, db1, dW2, db2, dWy, dby, dBu)
    return float(loss), grad


def fit_classifier(
    X_orig,
    y,
    vocab,
    seed=31,
    X_pert=None,
    U_std=None,
    alpha=0.0,
    use_pca=True,
    pca_dim=DEFAULT_PCA_DIM,
    hidden_dim=DEFAULT_HIDDEN_DIM,
    bottleneck_dim=DEFAULT_BOTTLENECK_DIM,
    lambda_w=DEFAULT_LAMBDA_W,
    lambda_b=DEFAULT_LAMBDA_B,
    maxiter=DEFAULT_MAXITER,
    prep=None,
    include_aux_head=None,
):
    """Fit direct, augmented, joint, representation, or repeat classifier with L-BFGS-B."""
    if prep is None:
        prep = fit_preprocessor(X_orig, use_pca=use_pca, pca_dim=pca_dim)
    Z_orig = transform_features(X_orig, prep)
    Z_pert = transform_features(X_pert, prep) if X_pert is not None else None
    y = np.asarray(y, dtype=np.int64)
    n_classes = int(vocab.shape[0])
    d_in = int(prep["d_in"])
    has_aux = (alpha > 0.0) if include_aux_head is None else bool(include_aux_head)
    if has_aux and (Z_pert is None or U_std is None):
        raise ValueError("Auxiliary supervision requires paired X_pert and U_std")

    theta0 = _init_classifier(seed, d_in, hidden_dim, bottleneck_dim, n_classes, has_aux)

    def fun(vec):
        return classifier_loss_and_grad(
            vec,
            Z_orig,
            y,
            d_in,
            hidden_dim,
            bottleneck_dim,
            n_classes,
            lambda_w=lambda_w,
            lambda_b=lambda_b,
            Z_pert=Z_pert,
            U_std=U_std,
            alpha=float(alpha),
            has_aux=has_aux,
        )

    res = minimize(
        fun,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "ftol": 1e-9, "gtol": 1e-6},
    )
    W0, W1, b1, W2, b2, Wy, by, Bu = _unpack_classifier(
        res.x, d_in, hidden_dim, bottleneck_dim, n_classes, has_aux
    )
    model = {
        "mode": "classifier",
        "prep": prep,
        "vocab": np.asarray(vocab, dtype=np.float64),
        "W0": W0,
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "Wy": Wy,
        "by": by,
        "Bu": Bu if Bu is not None else np.zeros((bottleneck_dim, 3), dtype=np.float64),
        "has_aux": bool(has_aux and alpha > 0.0),
        "temperature": 1.0,
        "opt_info": {
            "success": bool(res.success),
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "fun": float(res.fun),
            "message": str(res.message),
        },
    }
    return model


def _unpack_regressor(theta_vec, d_in, hidden_dim, bottleneck_dim):
    i = 0
    W0 = theta_vec[i : i + d_in * bottleneck_dim].reshape(d_in, bottleneck_dim)
    i += d_in * bottleneck_dim
    W1 = theta_vec[i : i + d_in * hidden_dim].reshape(d_in, hidden_dim)
    i += d_in * hidden_dim
    b1 = theta_vec[i : i + hidden_dim]
    i += hidden_dim
    W2 = theta_vec[i : i + hidden_dim * bottleneck_dim].reshape(hidden_dim, bottleneck_dim)
    i += hidden_dim * bottleneck_dim
    b2 = theta_vec[i : i + bottleneck_dim]
    i += bottleneck_dim
    Wreg = theta_vec[i : i + bottleneck_dim * 2].reshape(bottleneck_dim, 2)
    i += bottleneck_dim * 2
    breg = theta_vec[i : i + 2]
    i += 2
    Wr = theta_vec[i : i + bottleneck_dim * 3].reshape(bottleneck_dim, 3)
    i += bottleneck_dim * 3
    br = theta_vec[i : i + 3]
    return W0, W1, b1, W2, b2, Wreg, breg, Wr, br


def _init_regressor(seed, d_in, hidden_dim, bottleneck_dim):
    rng_main = child_rng(seed, "model_reg_main", 0, 0)
    W0 = rng_main.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, bottleneck_dim))
    W1 = rng_main.normal(0.0, math.sqrt(2.0 / d_in), size=(d_in, hidden_dim))
    b1 = np.zeros(hidden_dim, dtype=np.float64)
    W2 = rng_main.normal(0.0, 0.5 / math.sqrt(hidden_dim), size=(hidden_dim, bottleneck_dim))
    b2 = np.zeros(bottleneck_dim, dtype=np.float64)
    Wreg = rng_main.normal(0.0, 1.0 / math.sqrt(bottleneck_dim), size=(bottleneck_dim, 2))
    breg = np.zeros(2, dtype=np.float64)
    Wr = rng_main.normal(0.0, 1.0 / math.sqrt(bottleneck_dim), size=(bottleneck_dim, 3))
    br = np.zeros(3, dtype=np.float64)
    return _pack_arrays(W0, W1, b1, W2, b2, Wreg, breg, Wr, br)


def _huber_and_grad(pred, target, weight, delta=1.0):
    n = pred.shape[0]
    r = pred - target
    abs_r = np.abs(r)
    huber = np.where(abs_r <= delta, 0.5 * r * r, delta * (abs_r - 0.5 * delta))
    loss = weight * float(np.sum(huber)) / float(n)
    dpred = np.where(abs_r <= delta, r, delta * np.sign(r)) * (weight / float(n))
    return loss, dpred


def regressor_loss_and_grad(
    theta_vec,
    Z_orig,
    t_targets,
    y_r,
    d_in,
    hidden_dim,
    bottleneck_dim,
    lambda_w=DEFAULT_LAMBDA_W,
    lambda_b=DEFAULT_LAMBDA_B,
    Z_pert=None,
):
    """Exact Huber (theta, eps) + cross-entropy (w0w1) loss and gradient."""
    W0, W1, b1, W2, b2, Wreg, breg, Wr, br = _unpack_regressor(theta_vec, d_in, hidden_dim, bottleneck_dim)
    paired = Z_pert is not None
    w_view = 0.5 if paired else 1.0

    a1_o, sig1_o, u1_o, h_o = _encode_forward(Z_orig, W0, W1, b1, W2, b2)
    pred_o = h_o @ Wreg + breg
    logits_ro = h_o @ Wr + br
    loss_reg_o, dpred_o = _huber_and_grad(pred_o, t_targets, w_view, delta=1.0)
    loss_r_o, dlogits_ro = _softmax_ce_and_grad(logits_ro, y_r, w_view)
    loss = loss_reg_o + loss_r_o
    dWreg = h_o.T @ dpred_o
    dbreg = dpred_o.sum(axis=0)
    dWr = h_o.T @ dlogits_ro
    dbr = dlogits_ro.sum(axis=0)
    dh_o = dpred_o @ Wreg.T + dlogits_ro @ Wr.T
    dW0_o, dW1_o, db1_o, dW2_o, db2_o = _encode_backward(Z_orig, a1_o, sig1_o, u1_o, dh_o, W2)

    if paired:
        a1_p, sig1_p, u1_p, h_p = _encode_forward(Z_pert, W0, W1, b1, W2, b2)
        pred_p = h_p @ Wreg + breg
        logits_rp = h_p @ Wr + br
        loss_reg_p, dpred_p = _huber_and_grad(pred_p, t_targets, w_view, delta=1.0)
        loss_r_p, dlogits_rp = _softmax_ce_and_grad(logits_rp, y_r, w_view)
        loss += loss_reg_p + loss_r_p
        dWreg += h_p.T @ dpred_p
        dbreg += dpred_p.sum(axis=0)
        dWr += h_p.T @ dlogits_rp
        dbr += dlogits_rp.sum(axis=0)
        dh_p = dpred_p @ Wreg.T + dlogits_rp @ Wr.T
        dW0_p, dW1_p, db1_p, dW2_p, db2_p = _encode_backward(Z_pert, a1_p, sig1_p, u1_p, dh_p, W2)
    else:
        dW0_p = dW1_p = db1_p = dW2_p = db2_p = 0.0

    dW0 = dW0_o + dW0_p + lambda_w * W0
    dW1 = dW1_o + dW1_p + lambda_w * W1
    db1 = db1_o + db1_p + lambda_b * b1
    dW2 = dW2_o + dW2_p + lambda_w * W2
    db2 = db2_o + db2_p + lambda_b * b2
    dWreg += lambda_w * Wreg
    dbreg += lambda_b * breg
    dWr += lambda_w * Wr
    dbr += lambda_b * br

    reg_w = (
        float(np.sum(W0 * W0))
        + float(np.sum(W1 * W1))
        + float(np.sum(W2 * W2))
        + float(np.sum(Wreg * Wreg))
        + float(np.sum(Wr * Wr))
    )
    reg_b = (
        float(np.sum(b1 * b1))
        + float(np.sum(b2 * b2))
        + float(np.sum(breg * breg))
        + float(np.sum(br * br))
    )
    loss += 0.5 * lambda_w * reg_w + 0.5 * lambda_b * reg_b
    grad = _pack_arrays(dW0, dW1, db1, dW2, db2, dWreg, dbreg, dWr, dbr)
    return float(loss), grad


def fit_regressor(
    X_orig,
    thetas,
    epsilons,
    y_r,
    vocab,
    seed=31,
    X_pert=None,
    use_pca=True,
    pca_dim=DEFAULT_PCA_DIM,
    hidden_dim=DEFAULT_HIDDEN_DIM,
    bottleneck_dim=DEFAULT_BOTTLENECK_DIM,
    lambda_w=DEFAULT_LAMBDA_W,
    lambda_b=DEFAULT_LAMBDA_B,
    maxiter=DEFAULT_MAXITER,
    prep=None,
):
    """Fit continuous (theta, eps) + discrete r shared-bottleneck regressor."""
    if prep is None:
        prep = fit_preprocessor(X_orig, use_pca=use_pca, pca_dim=pca_dim)
    Z_orig = transform_features(X_orig, prep)
    Z_pert = transform_features(X_pert, prep) if X_pert is not None else None
    t_targets = np.column_stack(
        [
            (np.asarray(thetas, dtype=np.float64) - THETA_CENTER) / THETA_SCALE,
            (np.asarray(epsilons, dtype=np.float64) - EPS_CENTER) / EPS_SCALE,
        ]
    )
    y_r = np.asarray(y_r, dtype=np.int64)
    d_in = int(prep["d_in"])
    theta0 = _init_regressor(seed, d_in, hidden_dim, bottleneck_dim)

    def fun(vec):
        return regressor_loss_and_grad(
            vec,
            Z_orig,
            t_targets,
            y_r,
            d_in,
            hidden_dim,
            bottleneck_dim,
            lambda_w=lambda_w,
            lambda_b=lambda_b,
            Z_pert=Z_pert,
        )

    res = minimize(
        fun,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "ftol": 1e-9, "gtol": 1e-6},
    )
    W0, W1, b1, W2, b2, Wreg, breg, Wr, br = _unpack_regressor(res.x, d_in, hidden_dim, bottleneck_dim)
    return {
        "mode": "regressor",
        "prep": prep,
        "vocab": np.asarray(vocab, dtype=np.float64),
        "W0": W0,
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "Wreg": Wreg,
        "breg": breg,
        "Wr": Wr,
        "br": br,
        "temperature": 1.0,
        "opt_info": {
            "success": bool(res.success),
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "fun": float(res.fun),
            "message": str(res.message),
        },
    }


def fit_ridge_baseline(X_orig, y, vocab, prep=None, lam=10.0):
    """Fast closed-form primal ridge classifier on PCA coordinates for sanity benchmarking."""
    if prep is None:
        prep = fit_preprocessor(X_orig, use_pca=True, pca_dim=DEFAULT_PCA_DIM)
    Z = transform_features(X_orig, prep)
    n, d = Z.shape
    k = int(vocab.shape[0])
    Y = np.zeros((n, k), dtype=np.float64)
    Y[np.arange(n), np.asarray(y, dtype=np.int64)] = 1.0
    Z_aug = np.column_stack([Z, np.ones(n, dtype=np.float64)])
    reg = np.eye(d + 1, dtype=np.float64) * float(lam)
    reg[-1, -1] = 1e-6
    W = np.linalg.solve(Z_aug.T @ Z_aug + reg, Z_aug.T @ Y)
    return {"prep": prep, "vocab": vocab, "W": W}


def predict_ridge(model, X):
    Z = transform_features(X, model["prep"])
    if Z.ndim == 1:
        Z = Z[None, :]
    Z_aug = np.column_stack([Z, np.ones(Z.shape[0], dtype=np.float64)])
    scores = Z_aug @ model["W"]
    idx = np.argmax(scores, axis=1)
    return model["vocab"][idx]


def encode_bottleneck(model, X):
    Z = transform_features(X, model["prep"])
    single = Z.ndim == 1
    if single:
        Z = Z[None, :]
    _, _, _, h = _encode_forward(Z, model["W0"], model["W1"], model["b1"], model["W2"], model["b2"])
    return h[0] if single else h


def predict_logits(model, X):
    h = encode_bottleneck(model, X)
    if model["mode"] == "classifier":
        return h @ model["Wy"] + model["by"]
    raise ValueError("predict_logits only applies to classifier models")


def softmax(logits, temperature=1.0):
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    m = scaled.max(axis=-1, keepdims=True)
    e = np.exp(scaled - m)
    return e / e.sum(axis=-1, keepdims=True)


def fit_temperature(model, X_cal, y_cal):
    """Fit positive scalar temperature T in [0.2, 5.0] minimizing cross-entropy on disjoint calibration split."""
    logits = predict_logits(model, X_cal)
    y_cal = np.asarray(y_cal, dtype=np.int64)
    n = logits.shape[0]
    rows = np.arange(n)

    def nll(T):
        scaled = logits / float(T)
        m = scaled.max(axis=1, keepdims=True)
        shifted = scaled - m
        lse = np.log(np.exp(shifted).sum(axis=1))
        return float(-np.mean(shifted[rows, y_cal] - lse))

    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    T_opt = float(res.x)
    model["temperature"] = T_opt
    return T_opt, nll(1.0), float(res.fun)


def predict_batch(model, X, project_grid=False):
    """Return list of plain-float prediction dicts for batch feature matrix X."""
    h = encode_bottleneck(model, X)
    if h.ndim == 1:
        h = h[None, :]
    vocab = model["vocab"]
    out = []
    if model["mode"] == "classifier":
        logits = h @ model["Wy"] + model["by"]
        idx = np.argmax(logits, axis=1)
        for k in idx:
            out.append(
                {
                    "theta": float(vocab[int(k), 0]),
                    "eps": float(vocab[int(k), 1]),
                    "w0w1": float(vocab[int(k), 2]),
                }
            )
    elif model["mode"] == "regressor":
        pred_reg = h @ model["Wreg"] + model["breg"]
        logits_r = h @ model["Wr"] + model["br"]
        r_idx = np.argmax(logits_r, axis=1)
        for j in range(h.shape[0]):
            th = float(np.clip(THETA_CENTER + THETA_SCALE * pred_reg[j, 0], THETA_BOUNDS[0], THETA_BOUNDS[1]))
            ep = float(np.clip(EPS_CENTER + EPS_SCALE * pred_reg[j, 1], EPS_BOUNDS[0], EPS_BOUNDS[1]))
            r = float(R_VALUES[int(r_idx[j])])
            if project_grid:
                mask = np.abs(vocab[:, 2] - r) < 1e-6
                cand_idx = np.where(mask)[0]
                cand = vocab[cand_idx]
                dist2 = ((cand[:, 0] - th) / THETA_SCALE) ** 2 + ((cand[:, 1] - ep) / EPS_SCALE) ** 2
                best = int(cand_idx[int(np.argmin(dist2))])
                th, ep, r = float(vocab[best, 0]), float(vocab[best, 1]), float(vocab[best, 2])
            out.append({"theta": th, "eps": ep, "w0w1": r})
    else:
        raise ValueError(f"Unknown model mode: {model['mode']}")
    return out


def predict_aux(model, X_orig, X_pert):
    """Predict standardized incremental calibration shift u_tilde = (b, a, d) / stds."""
    h_o = encode_bottleneck(model, X_orig)
    h_p = encode_bottleneck(model, X_pert)
    return (h_p - h_o) @ model["Bu"]


def save_artifact(path, model):
    """Save frozen model parameters cleanly with zero pickled objects."""
    prep = model["prep"]
    arrays = {
        "mode_code": np.array(0 if model["mode"] == "classifier" else 1, dtype=np.int64),
        "use_pca": np.array(1 if prep["use_pca"] else 0, dtype=np.int64),
        "raw_scale": np.array(prep["raw_scale"], dtype=np.float64),
        "mu_x": np.asarray(prep["mu_x"], dtype=np.float64),
        "sd_x": np.asarray(prep["sd_x"], dtype=np.float64),
        "proj": np.asarray(prep["proj"], dtype=np.float64),
        "vocab": np.asarray(model["vocab"], dtype=np.float64),
        "W0": np.asarray(model["W0"], dtype=np.float64),
        "W1": np.asarray(model["W1"], dtype=np.float64),
        "b1": np.asarray(model["b1"], dtype=np.float64),
        "W2": np.asarray(model["W2"], dtype=np.float64),
        "b2": np.asarray(model["b2"], dtype=np.float64),
        "temperature": np.array(model.get("temperature", 1.0), dtype=np.float64),
    }
    if model["mode"] == "classifier":
        arrays["Wy"] = np.asarray(model["Wy"], dtype=np.float64)
        arrays["by"] = np.asarray(model["by"], dtype=np.float64)
        arrays["Bu"] = np.asarray(model["Bu"], dtype=np.float64)
        arrays["has_aux"] = np.array(1 if model.get("has_aux", False) else 0, dtype=np.int64)
    else:
        arrays["Wreg"] = np.asarray(model["Wreg"], dtype=np.float64)
        arrays["breg"] = np.asarray(model["breg"], dtype=np.float64)
        arrays["Wr"] = np.asarray(model["Wr"], dtype=np.float64)
        arrays["br"] = np.asarray(model["br"], dtype=np.float64)
    np.savez(path, **arrays)


def load_artifact(path):
    """Load frozen model artifact safely with allow_pickle=False."""
    with np.load(path, allow_pickle=False) as data:
        mode = "classifier" if int(data["mode_code"]) == 0 else "regressor"
        use_pca = bool(int(data["use_pca"]))
        proj = np.array(data["proj"], dtype=np.float64, copy=True)
        mu_x = np.array(data["mu_x"], dtype=np.float64, copy=True)
        sd_x = np.array(data["sd_x"], dtype=np.float64, copy=True)
        prep = {
            "mu_x": mu_x,
            "sd_x": sd_x,
            "use_pca": use_pca,
            "proj": proj,
            "raw_scale": float(data["raw_scale"]),
            "d_in": int(proj.shape[1]) if use_pca else int(mu_x.shape[0]),
        }
        model = {
            "mode": mode,
            "prep": prep,
            "vocab": np.array(data["vocab"], dtype=np.float64, copy=True),
            "W0": np.array(data["W0"], dtype=np.float64, copy=True),
            "W1": np.array(data["W1"], dtype=np.float64, copy=True),
            "b1": np.array(data["b1"], dtype=np.float64, copy=True),
            "W2": np.array(data["W2"], dtype=np.float64, copy=True),
            "b2": np.array(data["b2"], dtype=np.float64, copy=True),
            "temperature": float(data["temperature"]),
        }
        if mode == "classifier":
            model["Wy"] = np.array(data["Wy"], dtype=np.float64, copy=True)
            model["by"] = np.array(data["by"], dtype=np.float64, copy=True)
            model["Bu"] = np.array(data["Bu"], dtype=np.float64, copy=True)
            model["has_aux"] = bool(int(data["has_aux"]))
        else:
            model["Wreg"] = np.array(data["Wreg"], dtype=np.float64, copy=True)
            model["breg"] = np.array(data["breg"], dtype=np.float64, copy=True)
            model["Wr"] = np.array(data["Wr"], dtype=np.float64, copy=True)
            model["br"] = np.array(data["br"], dtype=np.float64, copy=True)
    return model
