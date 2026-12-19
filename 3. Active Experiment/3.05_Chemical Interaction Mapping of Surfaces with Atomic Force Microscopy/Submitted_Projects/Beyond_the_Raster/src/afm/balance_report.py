"""Offline paired scoring for the separate post-primary allocation sweep."""
from hashlib import sha256
import json

import numpy as np
from scipy.stats import binomtest

from .decision import N_NEAR, region_weights
from .decision_report import regional, sample_stats, summarize, validate_log
from .evaluate import score
from .experiment import protocol
from .reconstruct import reconstruct
from .reference import dense, grid
from .setup import REAL, RESULTS, RUNS, instrument, save_json


def read_log(slots, seed, p, s):
    obj = json.loads((RUNS / f"balance-{slots}-{seed}.json").read_text(encoding="utf-8"))
    if (obj["protocol"] != p or obj["balance_protocol"] != s or
            obj["slots"] != slots or obj["seed"] != seed):
        raise ValueError("Stale or mislabeled dose trajectory")
    return validate_log(obj["readings"], s)


def aggregate(trials, reference, s):
    """Keep the two tests within a trial and pair across arms by noise seed."""
    arms = {(r["slots"], r["seed"]): r for r in trials}
    expected = {(k, i) for k in s["slots"] for i in s["seeds"]}
    if set(arms) != expected or len(arms) != len(trials):
        raise ValueError("Expected exactly one trial per slot count and seed")
    target = reference["ring"]

    def success(row):
        return int(row["hit"] and row["gaps"]["ring"]*target > 0)

    summary, paired = {}, {}
    for k in s["slots"]:
        rows = [arms[k, i] for i in s["seeds"]]
        joint = sum(map(success, rows))
        ci = binomtest(joint, len(rows)).proportion_ci()
        summary[str(k)] = dict(local_reads=k*N_NEAR*3, n=len(rows),
                               joint=joint, joint_exact_95=[ci.low, ci.high],
                               **summarize(rows, reference))
        if k == 0:
            continue
        ring_error, contrast, changes = [], [], []
        for r in rows:
            base = arms[0, r["seed"]]
            ring_error.append(abs(r["gaps"]["ring"]-target) - abs(base["gaps"]["ring"]-target))
            contrast.append(r["near_contrast"] - base["near_contrast"])
            changes.append(success(r) - success(base))
        paired[str(k)] = dict(absolute_ring_error=sample_stats(ring_error),
                              near_contrast=sample_stats(contrast),
                              joint_wins=changes.count(1), joint_losses=changes.count(-1),
                              joint_ties=changes.count(0))
    return summary, paired


def analyse(s):
    p = protocol()
    xy = grid(p)
    w = region_weights(xy)
    probe = instrument(REAL)
    truth = dense(p)
    reference = regional(truth["total"], w)
    trials = []
    for k in s["slots"]:
        for seed in s["seeds"]:
            log = read_log(k, seed, p, s)
            coords = np.array([(r.x, r.y, r.z) for r in log], dtype="<f8")
            est = reconstruct(log, xy, p["heights_A"], probe)
            metric = score(truth, est, p)
            gaps = regional(est["total"], w)
            trials.append(dict(slots=k, seed=seed, n=len(log), seconds=round(log[-1].seconds, 8),
                               xyz_sha256=sha256(coords.tobytes()).hexdigest(), gaps=gaps,
                               total=metric["total"], near_contrast=metric["near_contrast"],
                               hit=metric["hit"]))
    summary, paired = aggregate(trials, reference, s)
    result = dict(protocol=s, reference_meV=reference, summary=summary, paired=paired,
                  paired_definition="Arm minus zero slots, matched by seed. Errors in meV.",
                  trials=trials)
    save_json(RESULTS / "balance.json", result)
    for slots, row in summary.items():
        print(slots, "slots:", row["ring"]["sign_correct"], "sign,", row["passed"],
              "map,", row["joint"], "joint of", row["n"], "near RMSE", row["near_contrast"])
