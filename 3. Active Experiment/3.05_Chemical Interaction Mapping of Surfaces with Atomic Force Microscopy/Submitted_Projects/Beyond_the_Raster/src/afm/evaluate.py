"""Score predictions post acquisition, never inside an acquisition function."""
import numpy as np


def contrast(u):
    return u - u.mean(axis=1, keepdims=True)


def rms(x):
    return float(np.sqrt(np.mean(x*x)) * 1000)


def score(truth, estimate, protocol):
    near = np.isin(protocol["heights_A"], protocol["near_A"])
    error = estimate["total"] - truth["total"]
    lateral = contrast(error)
    metrics = dict(total=rms(error), near_contrast=rms(lateral[near]),
                   total_by_z=list(map(rms, error)), contrast_by_z=list(map(rms, lateral)))
    metrics["hit"] = bool(all(metrics[k] <= limit for k, limit in protocol["targets_meV"].items())
                          and metrics["near_contrast"] < rms(contrast(truth["total"])[near]))
    for key in ("apex", "bulk"):
        if key in truth:
            metrics[key] = rms(estimate[key] - truth[key])
    if "sd" in estimate:
        half = 1.95996398454 * estimate["sd"]
        metrics["coverage"] = (np.abs(error) <= half).mean(axis=1).tolist()
        metrics["width"] = (2000*half.mean(axis=1)).tolist()
    return metrics
