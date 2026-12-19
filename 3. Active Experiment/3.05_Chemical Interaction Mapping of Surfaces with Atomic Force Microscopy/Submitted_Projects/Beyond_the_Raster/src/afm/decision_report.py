"""Offline-only scoring for the prospectively declared regional design comparison."""
import json
from collections import Counter
from hashlib import sha256

import numpy as np
from scipy.stats import binomtest, t

from .decision import REGIONS, region_weights
from .evaluate import score
from .experiment import protocol
from .measure import Reading
from .policy import COUNTS
from .reconstruct import LEVELS, reconstruct
from .reference import dense, grid
from .setup import REAL, RESULTS, RUNS, instrument, save_json


def regional(total, w):
    """Closest-plane energy differences, in meV."""
    return dict(zip(REGIONS, (1000*(w @ total[0])).tolist()))


def sample_stats(values):
    """Uncertainty in the *mean* across noise seeds; not a physical error bar."""
    a = np.asarray(values, dtype=float)
    n = len(a)
    sd = float(a.std(ddof=1))
    mean = float(a.mean())
    half = float(t.ppf(0.975, n-1)*sd/np.sqrt(n))
    return dict(n=n, mean=mean, sd=sd, mean_ci95=[mean-half, mean+half])


def gap_stats(values, target):
    a = np.array(values)
    correct = int(np.sum(a*target > 0))
    ci = binomtest(correct, len(a)).proportion_ci()
    return dict(**sample_stats(a), sign_correct=correct, exact_95=[ci.low, ci.high],
                bias=float(np.mean(a-target)), mae=float(np.abs(a-target).mean()))


def summarize(rows, reference):
    stats = {k: gap_stats([row["gaps"][k] for row in rows], v) for k, v in reference.items()}
    for metric in ("total", "near_contrast"):
        stats[metric] = float(np.mean([r[metric] for r in rows]))
        stats[metric+"_sd"] = float(np.std([r[metric] for r in rows], ddof=1))
    stats["passed"] = sum(row["hit"] for row in rows)
    return stats


def read_log(method, seed, p, s):
    obj = json.loads((RUNS / f"decision-{method}-{seed}.json").read_text(encoding="utf-8"))
    if (obj["protocol"] != p or obj["decision_protocol"] != s or
            obj["method"] != method or obj["seed"] != seed):
        raise ValueError("Stale trajectory")
    return validate_log(obj["readings"], s)


def validate_log(readings, s):
    """Check the full matched schedule before scoring a regional experiment."""
    log = [Reading(**r) for r in readings]
    schedule = [(z, 0.035 if i else 0.135) for z, n in zip(LEVELS, COUNTS) for i in range(n)]*3
    if (len(log) != s["reads"] or [(r.z, r.dwell) for r in log] != schedule
            or any(r.index != i for i, r in enumerate(log, 1))
            or not np.allclose([r.seconds for r in log], np.cumsum([r.dwell for r in log]),
                               atol=1e-8, rtol=0)
            or not np.isclose(log[-1].seconds, s["seconds"], atol=1e-8, rtol=0)
            or len({(r.x, r.y, r.z) for r in log}) != len(log)):
        raise ValueError("Unmatched trajectory")
    return log


def analyse(s):
    p = protocol()
    xy = grid(p)
    w = region_weights(xy)
    probe = instrument(REAL)
    truth = dense(p)
    reference = regional(truth["total"], w)
    trials = []
    summaries, intermediate, replay, schedules, paired = {}, {}, {}, {}, {}
    for method in s["methods"]:
        for seed in s["seeds"]:
            log = read_log(method, seed, p, s)
            coords = np.array([(r.x, r.y, r.z) for r in log], dtype="<f8")
            trajectory = sha256(coords.tobytes()).hexdigest()
            row = dict(method=method, seed=seed, xyz_sha256=trajectory, curve=[])
            for n in (100, 200, 300):
                est = reconstruct(log[:n], xy, p["heights_A"], probe)
                metric = score(truth, est, p)
                row["curve"].append(dict(n=n, seconds=round(log[n-1].seconds, 8),
                    gaps=regional(est["total"], w), total=metric["total"],
                    near_contrast=metric["near_contrast"], hit=metric["hit"]))
            raw = reconstruct(log, xy, p["heights_A"], probe, correct=False)
            raw_metric = score(truth, raw, p)
            row["uncorrected"] = dict(gaps=regional(raw["total"], w), total=raw_metric["total"],
                                      near_contrast=raw_metric["near_contrast"], hit=raw_metric["hit"])
            trials.append(row)
        rows = [r for r in trials if r["method"] == method]
        schedules[method] = len(Counter(r["xyz_sha256"] for r in rows))
        summaries[method] = summarize([r["curve"][-1] for r in rows], reference)
        intermediate[method] = {str((i+1)*5): summarize([r["curve"][i] for r in rows], reference)
                                for i in range(2)}
        replay[method] = summarize([r["uncorrected"] for r in rows], reference)
    for method in s["methods"]:
        if method == "fixed":
            continue
        paired[method] = {}
        for name, target in reference.items():
            def errors(arm):
                return {r["seed"]: abs(r["curve"][-1]["gaps"][name] - target)
                        for r in trials if r["method"] == arm}
            test, base = errors(method), errors("fixed")
            paired[method][name] = sample_stats([test[k]-base[k] for k in s["seeds"]])
    result = dict(protocol=s, reference_meV=reference, summary=summaries, paired=paired,
                  paired_definition="Per-seed absolute error minus fixed at 15 s, in meV.",
                  unique_xyz_schedules=schedules, intermediate=intermediate,
                  uncorrected_replay=replay, trials=trials)
    save_json(RESULTS / "decision.json", result)
    print("Reference meV", reference)
    for method, row in summaries.items():
        print(method, row["ring"], "corners", row["corners"]["mean"], "pooled",
              row["near_contrast"], "passes", row["passed"], "unique designs", schedules[method])
    print("Paired primary: active minus fixed absolute error", paired["active"]["ring"])
