"""Check the archived Sparse STEM CNN tables offline, without running a detector."""

import csv
import hashlib
import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "study/science/data"
RECEIPTS_SHA256 = "4a188741aa6e34cb4d7ca45530b3e88c6763fc7fadecfdea1dfc5ed32c2d732c"
ARMS = ("direct", "local_marked")
CODES = (4, 6, 7, 8, 10)  # measured residues out of 40


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path, count):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, strict=True))
    require(len(rows) == count, f"{path.name} has {len(rows)} rows, expected {count}")
    require(all(None not in r and None not in r.values() for r in rows), f"Malformed {path.name}")
    return rows


def one(rows, **keys):
    found = [r for r in rows if all(r[k] == str(v) for k, v in keys.items())]
    require(len(found) == 1, f"Expected one row for {keys}, found {len(found)}")
    return found[0]


def archived(receipts, study, filename):
    record = one(receipts, study=study, table=filename)
    path = DATA / study / filename
    require(hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"],
            f"Archived table differs from receipt for {study}/{filename}")
    return table(path, int(record["data_rows"]))


def close(actual, expected, label):
    # Stored rates come from floating-point divisions. Timings are compared exactly.
    require(abs(Decimal(actual) - expected) < Decimal("1e-12"),
            f"{label} reads {actual}, expected {expected}")


def metrics(row, hits, calls, targets, label):
    require(0 < hits <= min(calls, targets), f"Invalid counts for {label}")
    for key, value in (("precision", Decimal(hits) / calls),
                       ("recall", Decimal(hits) / targets),
                       ("F1" if "F1" in row else "f1", Decimal(2 * hits) / (calls + targets))):
        close(row[key], value, f"{label} {key}")


def rates(row):
    return f'{float(row["precision"]):.1%} / {float(row["recall"]):.1%}'


def grid(counts, times, effects):
    contrasts = table(ROOT / "paper/contrasts.csv", 5)
    sampling = table(ROOT / "paper/sampling.csv", 5)
    passes = {(arm, view): [] for arm in ARMS for view in ("pooled", "read_noise")}
    print("Precision / recall for native and noisy views pooled, then noisy views alone")
    print("Sampled    Direct pooled    Direct noisy     Local pooled     Local noisy")
    for n in CODES:
        percent = n * 2.5
        pooled = []
        pairs = []
        for arm in ARMS:
            views = {}
            for view in ("clean", "read_noise", "pooled"):
                label = f"{percent:g}% {arm} {view}"
                row = one(counts, model=arm, percent=percent, stress=view)
                views[view] = row
                hits, calls, truth = (int(row[k]) for k in ("hits", "calls", "truth"))
                copies = 2 if view == "pooled" else 1
                require(int(row["groups"]) == 21 and truth == 3133 * copies
                        and calls <= 150 * 21 * copies, f"Unexpected roster for {label}")
                require(int(row["addresses"]) == round(1024**2 * n / 40), f"Mask size for {label}")
                metrics(row, hits, calls, truth, label)
                # Compare integer counts with the 90% precision and 75% recall floors.
                if view != "clean" and 10 * hits >= 9 * calls and 4 * hits >= 3 * truth:
                    passes[arm, view].append(percent)

            total = views["pooled"]
            parts = (views["clean"], views["read_noise"])
            for key in ("hits", "calls", "truth"):
                require(int(total[key]) == sum(int(r[key]) for r in parts), f"{label} {key}")
            distance = sum(Decimal(r["mean_error_px"]) * int(r["hits"]) for r in parts)
            close(total["mean_error_px"], distance / int(total["hits"]), f"{label} distance")
            clock = one(times, arm=arm, n=n)
            require(total["warm_median_ms"] == clock["wall_ms"]
                    and total["warm_p95_ms"] == clock["p95"], f"{label} timing")
            require(Decimal(clock["wall_ms"]) < 100, f"{label} exceeds the warm time target")
            pooled.append(total)
            pairs.extend((rates(total), rates(views["read_noise"])))
            if arm == "direct":
                plotted = one(sampling, fraction=f"{percent:g}")
                for view, column in (("pooled", "pooled"), ("read_noise", "noisy")):
                    for measure in ("precision", "recall"):
                        value = 100 * Decimal(views[view][measure])
                        require(Decimal(plotted[f"{column}_{measure}"]) == round(value, 4),
                                f"{percent:g}% Figure 2 {column} {measure}")

        print(f"{percent:>5g}%     " + "   ".join(pairs))
        effect = one(effects, subset="screened", n=n, noisy=-1, rule="primary", reference=ARMS[1])
        delta = Decimal(pooled[0]["F1"]) - Decimal(pooled[1]["F1"])
        close(effect["F1"], delta, f"{percent:g}% F1 difference")
        paper = one(contrasts, fraction=f"{percent:g}")
        for name, r in zip(("direct", "local"), pooled):
            require(Decimal(paper[name + "F"]) == round(Decimal(r["F1"]), 4)
                    and Decimal(paper[name + "Time"]) == round(Decimal(r["warm_median_ms"]), 2),
                    f"{percent:g}% {name} supplement values")
        for column, key in (("delta", "F1"), ("lo", "F1_low"), ("hi", "F1_high")):
            require(Decimal(paper[column]) == round(100 * Decimal(effect[key]), 4),
                    f"{percent:g}% supplement {column}")

    for arm in ARMS:
        require(passes[arm, "pooled"] == [20, 25] and not passes[arm, "read_noise"],
                f"Unexpected threshold crossings for {arm}")
    print("At least 90% precision and 75% recall for both CNNs at 20% and 25% pooled.")
    print("Neither passed both targets with added noise alone.")


def comparison(counts, times, effects):
    paper = table(ROOT / "paper/comparison.csv", 3)
    direct = one(paper, method="direct")
    print("\n20% pooled         Calls   Hits  False  Missed      F1   Error px    Warm ms")
    for arm, name in (("direct", "Direct CNN"), ("local_marked", "Local + CNN"),
                      ("marked", "Fourier + CNN")):
        r = one(paper, method=arm)
        h, f, m = (int(r[k]) for k in ("hits", "false", "missed"))
        require(h + m == 6266 and f >= 0 and m >= 0, f"{arm} pooled count totals")
        metrics(r, h, h + f, h + m, arm)
        require(r["median_ms"] == one(times, arm=arm, n=8)["wall_ms"], f"{arm} median time")
        if arm in ARMS:
            source = one(counts, model=arm, stress="pooled", percent=20.0)
            require((h, h + f) == (int(source["hits"]), int(source["calls"])), f"{arm} calls")
            close(r["error"], Decimal(source["mean_error_px"]), f"{arm} localization")
        if arm != "direct":
            # The Fourier arm appears in the contrast archive, outside the 30-row count grid.
            effect = one(effects, subset="screened", n=8, noisy=-1, rule="primary", reference=arm)
            for key, source in (("precision", "p"), ("recall", "r"), ("f1", "F1"), ("error", "error")):
                close(effect[source], Decimal(direct[key]) - Decimal(r[key]), f"{arm} {key} effect")
        print(f'{name:17} {h+f:6} {h:6} {f:6} {m:7} {float(r["f1"]):7.4f}'
              f' {float(r["error"]):9.3f} {float(r["median_ms"]):10.2f}')

    local = Decimal(one(paper, method="local_marked")["median_ms"])
    saving = local - Decimal(direct["median_ms"])
    percent = saving * 100 / local
    require(round(saving, 2) == Decimal("19.14") and round(percent, 1) == Decimal("26.8"),
            "Timing reduction differs from the reported result")
    print(f"Direct saved {saving:.2f} ms per field ({percent:.1f}%) relative to local filling.")
    control = one(paper, method="local_marked")
    extra = int(direct["hits"]) - int(control["hits"])
    fewer = int(control["false"]) - int(direct["false"])
    print(f"Across both views, direct made {extra} more matches and {fewer} fewer false calls.")
    row = one(effects, subset="screened", n=8, noisy=-1, rule="primary", reference=ARMS[1])
    delta, lo, hi = (100 * Decimal(row[k]) for k in ("F1", "F1_low", "F1_high"))
    require(-1 < lo < 0 < hi < 1 and int(row["F1_valid"]) == 10000, "Archived F1 interval")
    print(f"Direct minus local F1 {delta:+.4f} points from unrounded scores,"
          f" archived 95% interval [{lo:+.2f}, {hi:+.2f}].")


def transfer(results):
    paper = table(ROOT / "paper/transfer.csv", 4)
    for stress in ("native", "noisy"):
        for model in ("direct", "completed"):
            label = f"{model} {stress} transfer"
            r = one(paper, stress=stress, model=model)
            source = one(results, method="cnn_" + model, condition=stress, rule="original", percent=20.0)
            for key, original in (("hits", "hits"), ("missed", "miss"), ("false", "false_calls"),
                                  ("blanks_with_calls", "incidents")):
                require(r[key] == source[original], f"{label} {key}")
            require(int(source["blank"]) == 80 and int(source["positive_views"]) == 80,
                    f"{label} roster")
            h, c, t = (int(source[k]) for k in ("hits", "calls", "truth"))
            require(c == h + int(r["false"]) and t == h + int(r["missed"]), f"{label} counts")
            metrics(source, h, c, t, label)
            for key in ("precision", "recall"):
                close(r[key], Decimal(source[key]), f"{label} {key}")
            if model == "direct" and stress == "noisy":
                print(f'Noisy transfer found {h}/{t} sites and flagged {r["blanks_with_calls"]}/80 intact fields.')


def supplied_sites():
    """Verify the separate one-inspection comparison, without estimating a new interval."""
    folder = ROOT / "follow-up"
    summary = table(folder / "summary.csv", 18)
    pairs = table(folder / "paired.csv", 15)
    decision = json.loads((folder / "decision.json").read_text(), parse_float=Decimal)
    paper = table(ROOT / "paper/sites.csv", 4)
    for calibration in ("local", "source_only"):
        for arm in ("direct", "completed"):
            source = one(summary, law="B", calibration=calibration, arm=arm)
            display = one(paper, calibration=calibration, method=arm)
            require(source["singletons"] == source["intact"] == "1024", "Supplied-site roster")
            require(source["correct"] == display["correct"]
                    and source["intact_alarms"] == display["intact_alarms"]
                    and source["upper95"] == display["upper_bound"], "Supplied-site count or alert bound")

    controls = ("completed", "normalized", "linear", "profile", "radial")
    results = {arm: one(summary, law="B", calibration="local", arm=arm)
               for arm in ("direct", *controls)}
    for name in controls:
        pair = one(pairs, law="B", calibration="local", candidate="direct", rival=name)
        wins, losses, ties = (int(pair[key]) for key in ("paired_wins", "paired_losses", "paired_ties"))
        gap = int(results["direct"]["correct"]) - int(results[name]["correct"])
        require(wins + losses + ties == 1024 and wins - losses == gap == int(pair["hit_delta"]),
                f"Paired counts against {name}")
    best = min(controls, key=lambda a: (-int(results[a]["correct"]), int(results[a]["intact_alarms"])))
    difference = int(results["direct"]["correct"]) - int(results[best]["correct"])
    require(best == decision["rival"] == "completed" and difference == decision["gain_count"] == -2,
            "Strongest observed comparator among five controls")
    require(Decimal(difference) / 1024 == decision["delta_recall"]
            and decision["decision"] == "no_go" and decision["repetitions"] == 10000,
            "Supplied-site decision record")
    # The paired field-level joint outcomes are unavailable. Read the archived endpoints.
    lo, hi = [100 * x for x in decision["paired_interval95"]]
    require(round(lo, 2) == Decimal("-1.27") and round(hi, 2) == Decimal("0.78"),
            "Archived supplied-site interval changed")
    print(f"Supplied sites only: direct minus best of five {100*difference/1024:+.2f} points."
          f" Completion led the observed panel. Archived 95% interval [{lo:+.2f}, {hi:+.2f}]"
          " reselected the strongest control per draw.")


def main():
    print("Archived CNN comparison on 21 previously studied WSe2 simulations.")
    print("Time is warm wall time on one CPU thread. No separate noisy-only timings were reported.")
    path = DATA / "receipts.csv"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == RECEIPTS_SHA256, "Data receipts changed")
    receipts = table(path, 29)
    counts, times, effects = (archived(receipts, "cnn", name + ".csv")
                              for name in ("emseek", "timing", "effects"))
    grid(counts, times, effects)
    comparison(counts, times, effects)
    transfer(archived(receipts, "transfer", "summary.csv"))
    supplied_sites()
    print("PASS  Archived arithmetic and table agreement only. No model or benchmark was run.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, InvalidOperation, csv.Error) as error:
        sys.exit(f"FAIL  {error}")
