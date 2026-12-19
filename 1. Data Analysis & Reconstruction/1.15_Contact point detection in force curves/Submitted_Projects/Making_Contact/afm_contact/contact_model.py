# Author: William W. Hyatt II

"""Use XGBoost to find the point of contact on each retraction curve."""

from time import perf_counter

import numpy as np
import xgboost as xgb
from scipy.ndimage import gaussian_filter1d

N_POINTS = 306


def features(force):
    """Compare the force at each sample with the minimum and the surrounding trend."""
    f = np.asarray(force, dtype=np.float32)
    if f.ndim != 2 or f.shape[1] != N_POINTS or not np.isfinite(f).all():
        raise ValueError(f"Expected a finite array with {N_POINTS} samples per curve")
    t = np.arange(N_POINTS)
    s = gaussian_filter1d(f, 2.0, axis=1)
    scale = np.maximum(np.ptp(s, axis=1, keepdims=True), 1e-6)
    low = s.min(axis=1, keepdims=True)
    rise = s - np.minimum.accumulate(s, axis=1)
    result = [
        np.broadcast_to(t, f.shape),
        t - s.argmin(axis=1, keepdims=True),
        s - low,
        (s - low) / scale,
        rise,
        np.maximum.accumulate(rise, axis=1),
        (s[:, :1] - s) / scale,
    ]
    for width in (3, 8, 16, 32):
        before = s - s[:, np.maximum(t - width, 0)]
        after = s[:, np.minimum(t + width, N_POINTS - 1)] - s
        result.extend([before, after, after - before])
    return np.stack(result, axis=-1, dtype=np.float32)


def train_model(X, target, threads=2, rounds=80, *, history=None):
    """Train XGBoost on every third sample, shifting the starting point between curves."""
    start = perf_counter()
    rows = np.arange(len(X))[:, None]
    cols = np.arange(0, N_POINTS, 3) + rows % 3
    data = X[rows, cols]
    dm = xgb.DMatrix(data.reshape(-1, X.shape[-1]), label=target[rows, cols].ravel(),
                     nthread=threads)
    params = dict(objective="binary:logistic", tree_method="hist", max_bin=128,
                  eta=0.11, max_depth=5, min_child_weight=15, reg_lambda=3,
                  subsample=0.85, colsample_bytree=0.85, seed=42, nthread=threads)
    if history is None:
        return xgb.train(params, dm, num_boost_round=rounds)

    elapsed = []
    class RoundTimer(xgb.callback.TrainingCallback):
        """Track how long XGBoost takes to train."""
        def after_iteration(self, model, epoch, evals_log):
            """Record the elapsed time at the end of each round."""
            elapsed.append(perf_counter() - start)
            return False

    log = {}
    params["eval_metric"] = "logloss"
    model = xgb.train(params, dm, num_boost_round=rounds, evals=[(dm, "train")],
                      evals_result=log, callbacks=[RoundTimer()], verbose_eval=False)
    for step, loss in enumerate(log["train"]["logloss"], start=1):
        history.append(dict(step=step, loss=loss, learning_rate=params["eta"],
                            elapsed_seconds=elapsed[step-1]))
    return model


def scores(model, X):
    """Estimate whether contact has occurred by each sample."""
    return model.inplace_predict(X.reshape(-1, X.shape[-1])).reshape(X.shape[:2])


def decode(probability, quantile=0.5):
    """Find the sample that best separates the regions before and after contact."""
    costs = np.cumsum(probability[:, :-1] - quantile, axis=1)
    return np.argmin(np.pad(costs, ((0, 0), (1, 0))), axis=1)


def save(model, path):
    """Save the trained XGBoost model."""
    model.save_model(path)


def load(path, threads):
    """Load XGBoost and set the number of CPU threads."""
    model = xgb.Booster()
    model.load_model(path)
    model.set_param({"nthread": threads})
    return model
