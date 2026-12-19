"""Check saved regional decisions and both-arm costs. No new simulation or bootstrap."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parent / "study"
MATCHED = "science/data/matched/"
DEFAULT = "evidence/recovery/aggregates/"
# The additional "step" stress is outside the eight-condition comparison.
MAIN = ("official", "steady", "smooth", "episode", "startup", "oscillatory", "hinge", "damage")
METHODS = ("fixed4", "fixed16", "starter", "matched", "wait", "projection", "quadratic",
           "compact", "pair_compact")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def payload(name):
    """Read only known local files and compare the exact bytes to the study manifest."""
    path = STUDY / name
    require(path.resolve() == path and path.is_file(), f"Missing or linked file {name}")
    data = path.read_bytes()
    entry = f"{hashlib.sha256(data).hexdigest()}  {name}"
    manifest = (STUDY / "PACKAGE.sha256").read_text(encoding="utf-8").splitlines()
    require(manifest.count(entry) == 1, f"Digest mismatch for {name}")
    return data


def table(name):
    return list(csv.DictReader(io.StringIO(payload(name).decode("utf-8-sig"))))


def one(rows, **keys):
    hits = [r for r in rows if all(r[k] == value for k, value in keys.items())]
    require(len(hits) == 1, f"Expected one row for {keys}, found {len(hits)}")
    return hits[0]


def totals(row):
    n, issued, refused, wrong, frames = (int(row[k]) for k in
                                       ("attempts", "issued", "refused", "wrong", "frames"))
    require(n == issued + refused and 0 <= wrong <= issued <= n, "Invalid report counts")
    require(2 * int(row["object_frames"]) == frames == 2 * int(row["reference_frames"]),
            "Object and reference costs disagree")
    return n, issued, refused, wrong, frames


def check_metrics(panel, pooled):
    """Recombine archived means using their original denominators."""
    n, issued, _, wrong, _ = totals(pooled)
    covered = sum(int(r["covered"]) for r in panel)
    require(covered == int(pooled["covered"]) and 0 <= covered <= issued, "Coverage count")
    for name, value in (("issue_rate", issued/n), ("wrong_per_attempt", wrong/n),
                        ("wrong_per_issue", wrong/issued), ("coverage_per_issue", covered/issued)):
        require(math.isclose(float(pooled[name]), value), f"Wrong denominator for {name}")
    for key in ("phase_rmse_rad_all", "gradient_rmse_rad_px_all", "phase_rmse_rad_issued",
                "gradient_rmse_rad_px_issued", "interval_width_rad", "scalar_mae_rad"):
        denominator = "attempts" if key.endswith("_all") else "issued"
        value = sum(float(r[key]) * int(r[denominator]) for r in panel if int(r[denominator]))
        require(math.isclose(value / int(pooled[denominator]), float(pooled[key])),
                f"Inconsistent {key} for {pooled['arm']}")


def check_estimator(data, stops, pairs):
    """Hold acquisition and report decisions fixed while replacing reconstruction."""
    a, c = data["pair_compact"], data["compact"]
    paired = one(pairs, scope="eight", trial="compact", comparator="pair_compact")
    issued = int(c["issued"])
    require(int(paired["same_look_common"]) == int(paired["both_issued"])
            == int(a["issued"]) == issued
            and int(paired["trial_only"]) == int(paired["comparator_only"]) == 0
            and int(paired["frames_saved"]) == 0 and int(a["frames"]) == int(c["frames"]),
            "Different reports or budgets in the estimator comparison")

    def timing(arm):
        return sorted((r["scope"], r["pairs"], r["reason"], r["attempts"], r["issued"], r["frames"])
                      for r in stops if r["arm"] == arm and r["scope"] in MAIN)

    require(timing("compact") == timing("pair_compact"), "Different per-condition stops")
    require(int(paired["trial_wrong_common"]) == int(c["wrong"])
            and int(paired["comparator_wrong_common"]) == int(a["wrong"]),
            "Wrong counts differ at common stops")
    require(int(paired["both_wrong"]) + int(paired["trial_only_wrong"]) == int(c["wrong"])
            and int(paired["both_wrong"]) + int(paired["comparator_only_wrong"]) == int(a["wrong"]),
            "Paired error decomposition differs from marginal counts")
    return (f"Same {issued:,} reports and {int(c['frames']):,} frames. "
            f"Mean of phase maps: {a['wrong']} wrong. "
            f"Aligned, weighted waves before phase extraction: {c['wrong']} wrong.")


def check_comparisons(data, pairs, intervals):
    """Identify the comparator for each saving and check the matched starter separately."""
    lines = []
    c = data["compact"]
    for arm, label in (("projection", "simple power projection"), ("matched", "adjusted starter")):
        control = data[arm]
        p = one(pairs, scope="eight", trial="compact", comparator=arm)
        ci = one(intervals, scope="eight", trial="compact", comparator=arm, metric="frame_saving")
        delta = int(c["issued"]) - int(control["issued"])
        saved = int(control["frames"]) - int(c["frames"])
        gain = saved / int(control["frames"])
        require(saved == int(p["frames_saved"]) and math.isclose(gain, float(ci["value"]))
                and math.isclose(gain, float(p["frame_saving"])) and int(ci["undefined"]) == 0
                and delta == int(p["trial_only"]) - int(p["comparator_only"]),
                f"Frame saving or report change disagrees for {arm}")
        lines.append(f"Vs {label}, Compact saved {saved:,} frames ({gain:.2%}) "
                     f"and issued {abs(delta):,} {'more' if delta > 0 else 'fewer'} readings.")
    calibration = json.loads(payload(MATCHED + "tolerance.json"))
    require(calibration == json.loads(payload("holography/stopping/matched.json"))
            and calibration["matched"] == calibration["target"]
            and calibration["n"] * 32 == calibration["counterfactual_frames"],
            "Adjusted starter calibration differs from the deployed cutoff")
    lines.append(f"Adjusting the starter cutoff used {calibration['n']:,} calibration histories "
                 f"({calibration['counterfactual_frames']:,} simulation frames outside the test).")
    return lines


def check_default():
    """Reconcile the independent 600-history default with its paid look and information."""
    result = ["", "Separate generator default, 600 attempts per method"]
    info = table(DEFAULT + "information.csv")
    for k in ("4", "8", "16"):
        row = one(info, setting="default", look=k)
        require(int(row["n"]) == 600 and int(row["passed64"]) == 0
                and float(row["high"]) < 64, "Default gate disagrees")
    result.append(f"Information at 16 pairs ranges from {float(row['low']):.2f} "
                  f"to {float(row['high']):.2f}, below 64.")
    summary = table(DEFAULT + "summary.csv")
    steps = table(DEFAULT + "steps.csv")
    for method in ("compact", "pooled16", "arithmetic16", "weighted16", "projection48"):
        r = one(summary, setting="default", method=method)
        n, issued, refused, wrong, cost = totals(r)
        step = one(steps, setting="default", arm=method)
        require(n == int(step["n"]) == 600 and int(step["look"]) == 16
                and cost == int(step["frames"]) == 32*n
                and issued == int(step["issued"]) == (0 if method == "compact" else n)
                and wrong == 0 and int(r["correct"]) == issued,
                "Default budget or report count disagrees")
        if not issued:
            require(r["wrong_per_issue"] == r["coverage_per_issue"] == "",
                    "Empty report denominator must stay undefined")
        if method in ("compact", "pooled16"):
            risk = f"{wrong}/{issued} wrong" if issued else "conditional error undefined"
            result.append(f"{method} issued {issued}, declined {refused}, spent {cost:,} frames, {risk}.")
    result.append(f"Each method used {cost // 2:,} specimen and {cost // 2:,} vacuum frames.")
    return result


def check():
    summary = table(MATCHED + "summary.csv")
    stops = table(MATCHED + "stops.csv")
    eight = [r for r in summary if r["scope"] == "eight"]
    extract = STUDY / "science" / "eight-conditions.csv"
    require(extract.is_file() and extract.resolve() == extract, "Missing or linked eight-condition CSV")
    with extract.open(encoding="utf-8-sig", newline="") as f:
        require(list(csv.DictReader(f)) == eight and len(eight) == 13, "Eight-condition CSV mismatch")
    for pooled in eight:
        check_metrics([one(summary, scope=s, arm=pooled["arm"]) for s in MAIN], pooled)
    data = {}
    lines = ["Eight simulated conditions, 19,200 attempts per method",
             "Method           Issued  Declined    Wrong     Frames"]
    for arm in METHODS:
        rows = [r for r in stops if r["scope"] in MAIN and r["arm"] == arm]
        for r in rows:
            k, n, issued, wrong, frames = (int(r[key]) for key in
                                          ("pairs", "attempts", "issued", "wrong", "frames"))
            require(k in (4, 8, 16) and frames == 2*k*n and 0 <= wrong <= issued <= n,
                    f"Invalid terminal accounting for {arm}")
        panel = []
        for scope in MAIN:
            stops_here = [r for r in rows if r["scope"] == scope]
            n, issued, wrong, frames = (sum(int(r[k]) for r in stops_here)
                                        for k in ("attempts", "issued", "wrong", "frames"))
            counts = (n, issued, n-issued, wrong, frames)
            require(n == 2400 and counts == totals(one(summary, scope=scope, arm=arm)),
                    f"Incorrect terminal counts for {scope}, {arm}")
            panel.append(counts)
        n, issued, refused, wrong, frames = map(sum, zip(*panel))
        data[arm] = one(summary, scope="eight", arm=arm)
        require(totals(data[arm]) == (n, issued, refused, wrong, frames),
                f"Terminal and pooled totals disagree for {arm}")
        lines.append(f"{arm:<15}{issued:>8,}{refused:>10,}{wrong:>9,}{frames:>11,}")

    # Charge each batch of new pairs to every attempt still active at that look.
    c, q = data["compact"], data["quadratic"]
    active, previous, spent = int(c["attempts"]), 0, 0
    lines.extend(["", "Compact decisions by cumulative pair count",
                  "Pairs    Entered   Issued   Declined   Continue   New frames"])
    for k in (4, 8, 16):
        rows = [r for r in stops if r["scope"] in MAIN and r["arm"] == "compact"
                and int(r["pairs"]) == k]
        issued = sum(int(r["issued"]) for r in rows)
        stopped = sum(int(r["attempts"]) for r in rows)
        cost = 2 * (k - previous) * active
        lines.append(f"{k:>5}{active:>11,}{issued:>9,}{stopped-issued:>11,}"
                     f"{active-stopped:>11,}{cost:>13,}")
        active, previous, spent = active - stopped, k, spent + cost
    require(active == 0 and spent == int(c["frames"]), "Cumulative charge disagrees")

    pairs = table(MATCHED + "comparisons.csv")
    lines.extend(["", "Estimator comparison", check_estimator(data, stops, pairs)])
    pair = one(pairs, scope="eight", trial="compact", comparator="quadratic")
    both, left, right, neither = (int(pair[k]) for k in
                                 ("both_issued", "trial_only", "comparator_only", "neither"))
    require(both + left == int(c["issued"]) and both + right == int(q["issued"])
            and both + left + right + neither == int(c["attempts"])
            and both == int(pair["same_look_common"]), "Paired reports disagree")
    saved = int(q["frames"]) - spent
    saving = saved / int(q["frames"])
    common, declined, exclusive = (int(pair["frames_saved_" + k])
                                   for k in ("common", "neither", "exclusive"))
    require(common == 0 and common + declined + exclusive == saved == int(pair["frames_saved"]),
            "Paired frame savings disagree")
    intervals = table(MATCHED + "bootstrap.csv")
    ci = one(intervals, scope="eight", trial="compact",
             comparator="quadratic", metric="frame_saving")
    require(math.isclose(saving, float(ci["value"])) and int(ci["undefined"]) == 0
            and int(ci["draws"]) == 10000 and float(ci["low"]) < saving < float(ci["high"]),
            "Bootstrap point estimate disagrees")
    lines.extend(["", "Forecast comparison", f"Compact saved {saved:,} frames ({saving:.2%}) vs quadratic.",
                  f"Archived paired 95% interval {float(ci['low']):.2%} to {float(ci['high']):.2%}.",
                  f"Both issued {both:,}. Compact alone issued {left}. Quadratic alone issued {right}.",
                  f"Both declined {neither:,}. These attempts saved {declined:,} frames."])
    lines.extend(check_comparisons(data, pairs, intervals))
    lines.extend(["", "Mean RMSE across all attempted maps, including refusals",
                  "Method          Phase (mrad)    Gradient (mrad/pixel)"])
    for arm in ("fixed16", "quadratic", "compact"):
        lines.append(f"{arm:<15}{1000*float(data[arm]['phase_rmse_rad_all']):>12.2f}"
                     f"{1000*float(data[arm]['gradient_rmse_rad_px_all']):>25.2f}")
    lines.extend(check_default())
    print("\n".join(lines))
    print("PASS archived acquisition arithmetic. No new trials.")


if __name__ == "__main__":
    try:
        check()
    except (OSError, KeyError, TypeError, ValueError, csv.Error, ZeroDivisionError) as exc:
        sys.exit(f"Acquisition check failed. {exc}")
