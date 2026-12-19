"""Replay the frozen paired reviews offline, validate every match, and write the two audit tables."""

import csv
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import paired_review as study

OUT = study.OUT


def refit(run, keep):
    """Apply the same fresh GP as run_checked to the same sites with only the keep mask changed."""
    if not np.any(keep):
        return None
    features, coords = study.scope.default_features(
        study.scope.threshold_sweep.sample()[0], 11
    )
    np.testing.assert_array_equal(coords, run.coords)
    idx = {tuple(rc): i for i, rc in enumerate(coords)}
    chosen = [idx[tuple(rc)] for rc in run.measured[keep]]
    model = study.scope.GPModel()
    model.fit(features[chosen], run.values[keep])
    pred, _ = model.predict(features)
    return float(np.sqrt(np.mean((pred - run.truth) ** 2)) / run.truth.std())


def selective_keep(used, decisions, discard):
    """Hold a candidate for review only on disagreement. This never reinstates rejected data."""
    return np.array(
        [
            bool(flag) and not (decision == "novelty" and i in discard)
            for i, (flag, decision) in enumerate(zip(used, decisions, strict=True), 1)
        ],
        bool,
    )


def score(row, run, log, discard, holdout=False):
    seed = row["seed"]
    eligible = np.array(run.roles) != "reference"
    ai = np.array([i not in discard for i in range(1, len(run.used) + 1)]) & eligible
    rules = run.used.copy()
    if np.any(rules & ~eligible):
        raise ValueError("Reference leaked into fit")
    masks = {"rules": rules, "claude": ai}
    if holdout:
        masks["selective"] = selective_keep(rules, run.decisions, discard)
    regions = study.scope.threshold_sweep.sample()[3]
    detail = []
    for i, (r, c, kind) in enumerate(log):
        entry = {
            "seed": seed,
            "reading": i + 1,
            "row": r,
            "col": c,
            "role": run.roles[i],
            "region": "+".join(k for k, mask in regions.items() if mask[r, c])
            or "outside",
            "injection": kind or "none",
            "eligible": int(eligible[i]),
            "rules_label": run.decisions[i],
            "claude_flag": int(i + 1 in discard),
        }
        for name, keep in masks.items():
            entry[name + "_excluded"] = int(not keep[i]) if eligible[i] else ""
        detail.append(entry)
    corrupted = np.array([kind is not None for _, _, kind in log])
    artifact = eligible & corrupted
    clean = eligible & ~corrupted
    result = {
        "seed": seed,
        "calls": len(log),
        "references": int(sum(~eligible)),
        "artifacts": int(sum(artifact)),
        "clean": int(sum(clean)),
    }
    for name, keep in masks.items():
        result[name + "_caught"] = int(sum(artifact & ~keep))
        result[name + "_lost"] = int(sum(clean & ~keep))
        result[name + "_error"] = refit(run, keep)
    if np.any(rules):
        np.testing.assert_allclose(
            result["rules_error"], run.rmse / run.truth.std(), rtol=1e-9
        )
    return result, detail


def paired(scans):
    """Resample entire paired scans. Never treat 600 correlated outcomes as independent runs."""
    n = len(scans)
    draws = np.random.default_rng(73012).integers(n, size=(20000, n))

    def column(key):
        return np.array([r[key] for r in scans], float)

    effects = {}
    for name, den in [("caught", "artifacts"), ("lost", "clean"), ("error", None)]:
        a, b = column("claude_" + name), column("rules_" + name)
        d = column(den) if den else np.ones(n)
        if not (np.isfinite(a).all() and np.isfinite(b).all() and d.sum()):
            effects[name] = None
            continue
        denom = d[draws].sum(axis=1)
        valid = denom > 0
        boot = (a - b)[draws].sum(axis=1)[valid] / denom[valid]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        effects[name] = [
            float(x)
            for x in [
                a.sum() / d.sum(),
                b.sum() / d.sum(),
                (a.sum() - b.sum()) / d.sum(),
                lo,
                hi,
            ]
        ]
        if name == "caught":
            delta = a - b
            flips = np.array(list(itertools.product((-1, 1), repeat=n)))
            effects["p"] = float(np.mean(np.abs(flips @ delta) >= abs(delta.sum())))
    return effects


def summarize(scans, details):
    print("Runs:", len(scans))
    print(
        {
            k: sum(r[k] for r in scans)
            for k in scans[0]
            if k != "seed" and not k.endswith("_error")
        }
    )
    for kind in (*study.scope.NEW_KINDS, "none", "all artifacts"):
        group = [
            r
            for r in details
            if r["eligible"]
            and (
                r["injection"] == kind
                or (kind == "all artifacts" and r["injection"] != "none")
            )
        ]
        print(
            kind,
            len(group),
            "both, Claude only, rules only, neither:",
            [
                sum((r["claude_excluded"], r["rules_excluded"]) == p for r in group)
                for p in [(1, 1), (1, 0), (0, 1), (0, 0)]
            ],
        )
    print("Claude, rules, difference, lower, upper")
    print(json.dumps(paired(scans), indent=2))
    for key in ["caught", "lost", "error"]:
        valid = [
            r
            for r in scans
            if r["claude_" + key] is not None and r["rules_" + key] is not None
        ]
        print(
            key,
            "Claude higher/equal/lower:",
            [
                sum(np.sign(r["claude_" + key] - r["rules_" + key]) == v for r in valid)
                for v in (1, 0, -1)
            ],
            "missing",
            len(scans) - len(valid),
        )


def evaluate(holdout=False):
    out, seeds = (OUT / "holdout", study.HOLDOUT) if holdout else (OUT, study.SEEDS)
    locked = list(study.verified(out, seeds))
    verified = []
    for row, run, log, _ in locked:
        path = out / f"response-{row['seed']}.json"
        saved = json.loads(path.read_text())
        verified.append((row, run, log, study.check_reply(row, saved)))
    if len(verified) != len(seeds):
        raise ValueError("Incomplete review")
    scans, details = [], []
    for review in verified:
        result, records = score(*review, holdout=holdout)
        scans.append(result)
        details.extend(records)
    return scans, details


def candidates(details):
    eligible = [r for r in details if r["eligible"]]
    groups = {}
    for name, subset in [
        ("all_candidates", [r for r in eligible if r["rules_label"] == "novelty"]),
        (
            "initiators",
            [
                r
                for r in eligible
                if r["rules_label"] == "novelty" and r["role"] != "neighbour"
            ],
        ),
        ("region_readings", [r for r in eligible if r["region"] != "outside"]),
    ]:
        for category, added in [("injected", True), ("clean", False)]:
            rr = [r for r in subset if (r["injection"] != "none") == added]
            groups[name + "_" + category] = {
                "readings": len(rr),
                "scans": len({r["seed"] for r in rr}),
                "flagged": sum(r["claude_flag"] for r in rr),
                "flagged_scans": len({r["seed"] for r in rr if r["claude_flag"]}),
                **{
                    who: sum(r[who + "_excluded"] for r in rr)
                    for who in ("rules", "claude", "selective")
                    if who + "_excluded" in eligible[0]
                },
            }
    return groups


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    for trial in [False, True]:
        print("Holdout" if trial else "Initial review")
        scans, details = evaluate(trial)
        summarize(scans, details)
        print(json.dumps(candidates(details), indent=2))
        if trial:
            print(
                "Mean errors",
                {
                    method: np.mean(
                        [
                            r[method + "_error"]
                            for r in scans
                            if r[method + "_error"] is not None
                        ]
                    ).item()
                    for method in ("rules", "claude", "selective")
                },
            )
        out = OUT / "holdout" if trial else OUT
        write_csv(out / "scans.csv", scans)
        write_csv(out / "readings.csv", details)
