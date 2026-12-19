"""Reproduce the compact, candidate-only AFM scoring results for Challenge 1.3."""
import argparse
import csv
import hashlib
import json
import os
import pickle
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata
import predict_compact as compact

KNOWN_FILES = {
    "gpt_decision_trace_0.pkl": "ec3ac3b8f3f43efed3a1b6d7bd51382cf6c762405b7c5bb365b17adf38d19eda",
    "gpt_decision_trace_1.pkl": "405070f786220aa74c3d559f22b1d5b09b5372516f0c330fe30f385f6fb6eb9f",
    "gpt_decision_trace_2.pkl": "24cf673a74442a8886af6f4b70d8d95b3c1bae26a729f94e525c541bab17f46b",
    "scan_main_0000.ibw": "0188e3ca896afd9f9b8b8dc1fa2978790b955ec3262a7e6fdd414c55234fce3d",
}
EXPECTED = {"fixed30": [(26, 46), (22, 39), (32, 59)], "purged30": [(26, 45), (22, 38), (30, 57)]}


def checked(directory, name):
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Get the original file from the Challenge 1.3 data link in README.md.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != KNOWN_FILES[name]:
        raise ValueError(f"{path.name} does not match the original challenge file checksum.")
    return data


def load_data(directory):
    """Decode the published PFM amplitude channel and the three verified choice logs."""
    raw = checked(directory, "scan_main_0000.ibw")
    scan = np.frombuffer(raw, "<f4", count=6 * 256 * 256, offset=384).reshape(6, 256, 256)[2]
    scan = (scan - scan.min()) / np.ptp(scan)
    starts = {}
    for y in range(237):
        for x in range(237):
            starts.setdefault(scan[y, x].item(), []).append((x, y))
    a = np.empty((3, 100, 20, 20, 20))
    labels = np.empty((3, 100), dtype=int)
    positions = np.empty((3, 100, 20, 2), dtype=int)
    for t in range(3):
        # Unpickle only the exact original challenge bytes checked above.
        trace = pickle.loads(checked(directory, f"gpt_decision_trace_{t}.pkl"))
        if len(trace) != 100:
            raise ValueError(f"Expected 100 rounds in trace {t}.")
        for r in range(100):
            decision = trace[r]
            patches = np.asarray(decision["patches"])
            label = int(decision["selected_candidate"])
            if patches.shape != (20, 20, 20) or not 0 <= label < 20:
                raise ValueError(f"Invalid patch or choice at trace {t}, round {r + 1}.")
            a[t, r] = patches
            labels[t, r] = label
            for j, patch in enumerate(patches):
                xy = [(x, y) for x, y in starts.get(patch[0, 0].item(), ())
                      if np.array_equal(scan[y:y + 20, x:x + 20], patch)]
                if len(xy) != 1:
                    raise ValueError(f"Patch registration is not unique at trace {t}, round {r + 1}, candidate {j}.")
                positions[t, r, j] = xy[0]
    if not np.array_equal(a[0], a[1]) or np.sum(labels[0] == labels[1]) != 1:
        raise ValueError("The trace 0/1 same-candidate check failed.")
    return a, labels, positions


def score_purged(x, labels, positions, t):
    """Refit only on surviving first-30 candidates; coordinates never enter the utility."""
    out = []
    n_used = []
    first = np.arange(30)
    for r in range(30, 100):
        delta = np.abs(positions[:30, :, None, :] - positions[r, None, None, :, :])
        allow = (delta.max(-1) >= 20).all(-1)
        keep = allow[first, labels[:30]] & (allow.sum(1) >= 2)
        q = x[:30][keep]
        a = allow[keep]
        win = labels[:30][keep]
        nxt = x[r:r + 1]
        if not len(q):
            raise ValueError("No training choices after masking.")
        if compact.MODE[t] == "train":
            pool = q[a]
            mu, sigma = pool.mean(0), np.maximum(pool.std(0), 1e-9)
            qz = ((q - mu) / sigma).clip(-4, 4)
            nz = ((nxt - mu) / sigma).clip(-4, 4)
        elif compact.MODE[t] == "rank":
            n = a.sum(1, keepdims=True)[..., None]
            rq = rankdata(np.where(a[..., None], q, np.inf), axis=1)
            qz = np.where(a[..., None], (rq - (n + 1) / 2) / np.sqrt((n * n - 1) / 12), 0)
            nz = compact.standard(nxt, {"mode": "rank"})
        else:
            mask = a[..., None]
            n = a.sum(1, keepdims=True)[..., None]
            mu = (q * mask).sum(1, keepdims=True) / n
            sd = np.sqrt((((q - mu) ** 2) * mask).sum(1, keepdims=True) / n)
            qz = np.where(mask, ((q - mu) / np.maximum(sd, 1e-9)).clip(-3, 3), 0)
            nz = compact.standard(nxt, {"mode": "z"})
        ids = np.arange(len(q))
        def objective(w):
            s = np.where(a, qz @ w, -np.inf)
            p = softmax(s, axis=1)
            p[ids, win] -= 1
            return (logsumexp(s, axis=1) - s[ids, win]).sum() + 2.5 * (w @ w), \
                np.einsum("ij,ijk->k", p, qz) + 5 * w
        fit = minimize(objective, np.zeros(qz.shape[-1]), jac=True, method="L-BFGS-B",
                       options={"maxiter": 250, "ftol": 1e-9})
        if not fit.success:
            raise RuntimeError(fit.message)
        out.append(nz[0] @ fit.x)
        n_used.append(len(q))
    return np.array(out), np.array(n_used)


def ranks(scores):
    # All headline predictions are untied. Stable sort uses lower candidate ID to break any tie.
    return np.argsort(np.argsort(-np.round(scores, 10), axis=1, kind="stable"), axis=1) + 1


def execute(source, run_purge=True):
    a, lab, pos = load_data(source)
    models = {}
    metrics = []
    scores = {}
    used = {}
    for t in range(3):
        X = compact.features(a[t], t)
        m = compact.train(X[:30], lab[t, :30], t)
        models[str(t)] = m
        fx, _ = compact.predict(X[30:], m)
        for protocol in ["fixed30", "purged30"] if run_purge else ["fixed30"]:
            z, n = (fx, np.full(70, 30, dtype=int)) if protocol == "fixed30" else score_purged(X, lab[t], pos[t], t)
            pred_ranks = ranks(z)
            if any(len(np.unique(np.round(row, 10))) != 20 for row in z):
                raise ValueError(f"Unexpected tied values for {protocol}, trace {t}.")
            truth = pred_ranks[np.arange(70), lab[t, 30:]]
            k1, k3 = int(np.sum(truth == 1)), int(np.sum(truth <= 3))
            if (k1, k3) != EXPECTED[protocol][t]:
                raise AssertionError((protocol, t, (k1, k3), EXPECTED[protocol][t]))
            metrics.append(dict(protocol=protocol, trace=t, test_rounds=70, top1_hits=k1, top3_hits=k3,
                                top1_pct=round(100 * k1 / 70, 4), top3_pct=round(100 * k3 / 70, 4)))
            scores[(protocol, t)] = z
            used[(protocol, t)] = n
    for protocol in EXPECTED:
        rows = [x for x in metrics if x["protocol"] == protocol]
        if rows:
            k1, k3 = (sum(x[k] for x in rows) for k in ("top1_hits", "top3_hits"))
            metrics.append(dict(protocol=protocol, trace="all", test_rounds=210, top1_hits=k1, top3_hits=k3,
                                top1_pct=round(100 * k1 / 210, 4), top3_pct=round(100 * k3 / 210, 4)))
    return a, lab, models, metrics, scores, used


def dump(directory, result):
    a, labels, models, metrics, scores, used = result
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0]))
        w.writeheader()
        w.writerows(metrics)
    (directory / "compact_weights.json").write_text(json.dumps(models, indent=2) + "\n", encoding="utf-8")
    with (directory / "candidate_scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "trace", "round", "candidate", "gpt_selected", "score", "rank", "model_probability",
                    "train_rounds_retained"])
        for (protocol, t), z in scores.items():
            order = ranks(z)
            p = softmax(z, axis=1)
            for i in range(len(z)):
                for j in range(20):
                    w.writerow([protocol, t, i + 31, j, int(labels[t, i + 30] == j),
                                f"{z[i,j]:.10f}", order[i,j], f"{p[i,j]:.10f}", used[(protocol, t)][i]])
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True, help="folder containing the four original competition files")
    ap.add_argument("--output-dir", type=Path, default=Path("results"))
    ap.add_argument("--skip-purge", action="store_true", help="run the faster frozen fit only")
    args = ap.parse_args()
    metrics = dump(args.output_dir, execute(args.data_dir, not args.skip_purge))
    for m in metrics:
        print(f"{m['protocol']:8s} trace {m['trace']} | Top 1 {m['top1_hits']}/{m['test_rounds']} | "
              f"Top 3 {m['top3_hits']}/{m['test_rounds']}")


if __name__ == "__main__":
    main()
