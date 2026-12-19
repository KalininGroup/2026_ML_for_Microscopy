"""Fixed 48-map experiments. Evaluation labels never enter registration."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import method as m
from .lab import ARMS, OUT, config, libraries, run, save, training_samples
from .stats import describe, flags, metrics, transitions

LEVELS = ("easy", "medium", "hard")
PROFILES = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")


def paired_indices(labels):
    rng = np.random.default_rng(3102)
    level = np.array([row["level"] for row in labels])
    blocks = [np.flatnonzero(level == l) for l in LEVELS]
    assert [len(block) for block in blocks] == [16, 16, 16]
    return [rng.choice(block, size=(10000, len(block))) for block in blocks]


def contrast(test, base, indices):
    change = test["near"].astype(int) - base["near"]
    weighted = sum(w * change[idx].mean(axis=1) for w, idx in enumerate(indices, 1)) / 6
    return dict(transition=transitions(base, test),
                interval_pp=np.percentile(100 * weighted, [2.5, 97.5]))


def profiles(labels, predicted, hits, references):
    rows = {}
    group = np.array([row["profile"] for row in labels])
    for key in PROFILES:
        idx = np.flatnonzero(group == key)
        assert len(idx) == 12
        _, outcomes, confusion = metrics([predicted[i] for i in idx], [labels[i] for i in idx])
        row = dict(n=len(idx), near=int(hits["near"][idx].sum()),
                   exact=int(hits["exact"][idx].sum()), confusion=confusion)
        for name, other in references.items():
            row[name] = transitions({k: other[k][idx] for k in hits}, outcomes)
        rows[key] = row
    return rows


def gaps(scores, triples, idx=None):
    if idx is None:
        idx = np.argmax(scores, axis=1)
    high = scores.max(axis=1)
    order = np.sort(scores, axis=1)
    close = flags(triples[None], triples[idx, None]).all(axis=2)
    other = np.where(~close, scores, -np.inf).max(axis=1)
    return dict(peak=describe(high), gap=describe(high - order[:, -2]),
                outside=describe(other), far_gap=describe(high - other),
                ties=int((high == order[:, -2]).sum()))


def ambiguity(results, arm, names, nominal, hits, ref):
    triples = np.array(names)
    chosen = np.array([r.index for r in results])
    eta = np.stack([r.eta for r in results])
    penalized = np.stack([r.score for r in results])
    raw = np.stack([r.raw for r in results])
    best_raw = np.stack([r.max_raw for r in results])
    np.savez(OUT / f"{arm}.npz", triples=triples, chosen=chosen, eta=eta,
             penalized=penalized, raw_at_fit=raw, max_raw=best_raw)
    winner_eta = eta[np.arange(len(results)), chosen]
    at_bound = np.isclose(abs(winner_eta - m.CENTER), m.RADIUS, rtol=0, atol=1e-12)
    gain = raw[np.arange(len(results)), chosen] - nominal
    adjusted = gain > 1e-12
    return dict(penalized=gaps(penalized, triples, chosen), raw=gaps(best_raw, triples),
                boundary=int(at_bound.any(axis=1).sum()),
                bounds=dict(zip(m.AXES, at_bound.sum(axis=0).tolist())),
                avg_abs_correction=dict(zip(m.AXES, abs(winner_eta - m.CENTER).mean(axis=0))),
                rho_gain=describe(gain), gain_n=int(adjusted.sum()),
                gain_lost=int((adjusted & ref["near"] & ~hits["near"]).sum()),
                gain_still_wrong=int((adjusted & ~ref["near"] & ~hits["near"]).sum()),
                gain_unresolved=int((adjusted & ~hits["near"]).sum()))


def select(rows, pilot):
    def rate(arm):
        return rows[arm]["metrics"]["overall"]

    shrink = min(("reg1", "reg2", "reg3"),
                 key=lambda a: (-rate(a), -rows[a]["exact"], config(a)["penalty"]))
    eligible = [a for a in ("curve", "bias", "tip", "joint")
                if rate(a) > rate("affine") and pilot[a]["projected240"] < 1440]
    extension = min(eligible, default=None, key=lambda a: (
        -rate(a), len(config(a)["free"]), pilot[a]["total"], a))
    return dict(shrink=shrink, extension=extension, eligible=eligible)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("development", "diagnostic"))
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args()
    start = 12 if args.phase == "development" else 60
    if start == 60:
        lock = json.loads(Path("notes/a1/lock.json").read_text())
        for alias, source in lock["aliases"].items():
            assert config(alias) == config(source)
    banks, setup = libraries(ARMS)
    pairs = list(training_samples(start, start + 48))
    labels = [label for _, label in pairs]
    indices = paired_indices(labels)
    references, rows, trials = {}, {}, {}
    for arm in ARMS:
        predictions, results, times = [], [], []
        for sample, _ in pairs:
            p, result, mode, t = run(banks, arm, sample)
            predictions.append(p)
            results.append(result)
            times.append(t)
        metric, hits, confusion = metrics(predictions, labels)
        if arm in ("official", "nominal"):
            references[arm] = hits
        if arm == "nominal":
            nominal = np.array([r.raw[r.index] for r in results])
        trials[arm] = (metric, hits, confusion, predictions, results, times, mode)
        save(arm + "_local.json", dict(truth=labels, predicted=predictions, seconds=times))
        print(arm, metric["overall"], int(hits["near"].sum()), int(hits["exact"].sum()), flush=True)
    for arm, (metric, hits, confusion, predictions, results, times, mode) in trials.items():
        if results[0] is not None:
            detail = ambiguity(results, arm, banks[mode].triples, nominal, hits,
                               references["nominal"])
        else:
            detail = None
        contrasts = {}
        for ref, outcomes in references.items():
            stats = contrast(hits, outcomes, indices)
            stats["delta_pp"] = 100 * (metric["overall"] - trials[ref][0]["overall"])
            contrasts[ref] = stats
        row = dict(metrics=metric, near=int(hits["near"].sum()), exact=int(hits["exact"].sum()),
                   confusion=confusion, profiles=profiles(labels, predictions, hits, references),
                   contrasts=contrasts, details=detail, prediction_seconds=sum(times),
                   build_seconds=setup[mode])
        if results[0] is not None:
            n = sum(row["profiles"][p]["near"] for p in PROFILES[:2])
            a = sum(row["profiles"][p]["near"] for p in PROFILES[2:])
            vs_off = n - sum(rows["official"]["profiles"][p]["near"] for p in PROFILES[:2])
            vs_nom = a - sum(rows.get("nominal", row)["profiles"][p]["near"] for p in PROFILES[2:])
            row["screen"] = dict(nominal_hits=n, affected_hits=a, vs_official=vs_off,
                                 vs_nominal=vs_nom, passed=vs_off >= -1 and vs_nom > 0)
        rows[arm] = row
        save(arm + ".json", row)

    summary = dict(phase=args.phase, start=start, stop_inclusive=start + 47,
                   n=48, rows=rows, setup=setup)
    if start == 12:
        pilot = json.loads(args.pilot.read_text())["timing"]
        summary["selection"] = select(rows, pilot)
        print("training choices", summary["selection"])
    save("summary.json", summary)


if __name__ == "__main__":
    main()
