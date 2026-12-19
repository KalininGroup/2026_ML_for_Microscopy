"""A standard outlier detector instead of our checks: an isolation forest on the 50 curves of each 3.14 scan.

It sees the same scans as the plain loop in scripts/threshold_sweep.py (same starting points, same added artifacts) and
gives every curve a score for how unusual it is. We then throw the unusual curves away and make the map again.
The input and the limit were chosen on seeds 0-19 only; seeds 100-199 are the result.

    python scripts/isolation_baseline.py              # all scans, writes results/isolation.csv
    python scripts/isolation_baseline.py --report     # the tables and results/isolation.png
"""
import argparse
import csv
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import report_threshold
import threshold_sweep
from novelty import ARTIFACT_KINDS, ArtifactTwin, check_shape, corrupt, run_checked
from plots import AXIS, GRID, INK, MUTED
from sampling import STRATEGIES, GPModel, default_features, run_experiment
from twin import ArrayTwin

LOWEST = 400  # ordinary readings less unusual than this are not written to the file
TREES = 500  # scikit-learn's default is 100; more trees give steadier scores
CHOSEN, LIMIT = "shape numbers", 614  # the best input and limit on seeds 0-19; --report checks both
FILE = ROOT / "results" / "isolation.csv"
SHOWN = {  # inputs in the figure -> label, colour, label below the line or above (the three colours of report_threshold, checked for colour-blind readers)
    "shape numbers": ("forest on our four shape numbers", "#257de0", -14),
    "shape": ("forest on the curve's shape", "#00a6a6", -14),
    "current": ("forest on the raw curve", "#c2410c", 12),
}


# ---------------------------------------------------------------------------------------------------- the detector

def shape_numbers(curves):
    """The four numbers novelty.check_shape looks at: trend, points at the maximum, noise, largest jump."""
    out = []
    for curve in curves:
        residual = curve - np.median(np.lib.stride_tricks.sliding_window_view(np.pad(curve, 4, mode="edge"), 9), axis=1)
        low, high = np.percentile(curve, [5, 95])
        span = max(high - low, 1e-30)
        trend = np.corrcoef(np.argsort(np.argsort(curve)), np.arange(curve.size))[0, 1]
        noise = 1.4826 * np.median(np.abs(residual - np.median(residual))) / span
        out.append([trend, np.sum(curve == curve.max()), noise, np.abs(residual).max() / span])
    return np.array(out, dtype=float)


INPUTS = {  # what the forest sees of a scan; curves has one row per measurement
    "current": lambda curves: curves * 1e12,
    "log current": lambda curves: np.log10(np.clip(curves, 1e-13, None)),
    "shape": lambda curves: curves / np.maximum(np.subtract(*np.percentile(curves, [95, 5], axis=1)), 1e-30)[:, None],
    "shape numbers": shape_numbers,
    "shape numbers + current": lambda curves: np.column_stack([shape_numbers(curves), [measure_property(curve) for curve in curves]]),
}


def scores(data, seed):
    """scikit-learn's score for every curve: the lower, the more unusual."""
    from sklearn.ensemble import IsolationForest

    return IsolationForest(n_estimators=TREES, random_state=seed).fit(data).score_samples(data)


def unusual(scores):
    """The score as a whole number from 0 to 1000; the higher, the more unusual. scikit-learn's automatic limit is 500."""
    return np.round(-1000 * np.asarray(scores)).astype(int)


RULES = {  # which curves are thrown away
    "5%": lambda scores: scores < np.percentile(scores, 5),  # scikit-learn, told the true share of added artifacts
    "auto": lambda scores: scores < -0.5,  # scikit-learn's automatic limit
    "limit": lambda scores: unusual(scores) > LIMIT,  # one limit for all scans, chosen on seeds 0-19
}


# ---------------------------------------------------------------------------------------------------- the scans

def measure_property(curve):
    voltage = threshold_sweep.sample()[2]
    return float(np.log10(max(curve[(voltage >= 1.0) & (voltage <= 1.25)].mean(), 1e-13)))


def plain_scan(strategy, seed):
    """The plain loop of the threshold sweep. readings: curve, pixel, added artifact or None, real reading in a region?"""
    image, curves, voltage, masks = threshold_sweep.sample()
    seen = []

    class Twin(ArtifactTwin):
        def measure(self, row, col):
            seen.append(super().measure(row, col))
            return seen[-1]

    twin = Twin(ArrayTwin(image, curves, voltage), rate=0.05, seed=seed)
    run = run_experiment(twin, measure_property, strategy, n_seed=10, budget=40, seed=seed)
    readings = [SimpleNamespace(curve=curve, pixel=(row, col), kind=kind, region=kind is None and any(mask[row, col] for mask in masks.values()))
                for curve, (row, col, kind) in zip(seen, twin.log)]
    return SimpleNamespace(run=run, readings=readings)


def map_error(scan, keep):
    """The map from the readings we keep, scored as everywhere else: error divided by the spread of the true map."""
    run = scan.run
    features, coords = default_features(threshold_sweep.sample()[0], 11)
    index_of = {tuple(p): i for i, p in enumerate(coords.tolist())}
    rows = np.array([index_of[r.pixel] for r in scan.readings])
    model = GPModel()
    model.fit(features[rows[keep]], run.values[keep])
    return float(np.sqrt(np.mean((model.predict(features)[0] - run.truth) ** 2)) / run.truth.std())


def trial(job):
    """One scan, judged by the forest with every input."""
    strategy, seed = job
    scan = plain_scan(strategy, seed)
    curves = np.array([r.curve for r in scan.readings])
    rows = []
    artifact, region = np.array([r.kind is not None for r in scan.readings]), np.array([r.region for r in scan.readings])
    shape = np.array([check_shape(curve) is not None for curve in curves])
    references = {  # the same in every row of a scan: no checks, our shape check alone, and removing exactly the added artifacts
        "plain_error": scan.run.rmse[-1] / float(scan.run.truth.std()), "error_perfect": map_error(scan, ~artifact),
        "caught_shape": int(shape[artifact].sum()), "thrown_shape": int(shape[~artifact].sum()),
        "thrown_regions_shape": int(shape[region].sum()), "error_shape": map_error(scan, ~shape)}
    for name, see in INPUTS.items():
        score = scores(see(curves), seed)
        listed = lambda which: " ".join(str(v) for v in sorted(unusual(score)[which], reverse=True))
        row = {"input": name, "strategy": strategy, "seed": seed, "artifacts": listed(artifact), "regions": listed(region),
               "others": listed(~artifact & ~region & (unusual(score) > LOWEST)),
               **references}
        for rule, flag in RULES.items():
            out = flag(score)
            row.update({f"caught_{rule}": int(out[artifact].sum()), f"thrown_{rule}": int(out[~artifact].sum()),
                        f"thrown_regions_{rule}": int(out[region].sum()), f"error_{rule}": map_error(scan, ~out)})
        lost = RULES["limit"](score) & ~artifact
        row["lost_pixels"] = " ".join("{}:{}".format(*r.pixel) for r, gone in zip(scan.readings, lost) if gone)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------- the report

def load():
    with FILE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("artifacts", "regions", "others"):
            row[key] = np.array([int(v) for v in row[key].split()], dtype=int)
    return rows


def at_limit(rows, limit):
    """Added up over scans when every curve more unusual than `limit` is thrown away. Real readings include the regions."""
    count = lambda key: int(sum((row[key] > limit).sum() for row in rows))
    return {"caught": count("artifacts"), "thrown": count("regions") + count("others"), "regions": count("regions")}


def needed_limit(rows, wanted):
    """The highest limit (fewest real readings thrown away) that still catches `wanted` artifacts."""
    return next((limit for limit in range(1000, LOWEST - 1, -1) if at_limit(rows, limit)["caught"] >= wanted), None)


def checks(seeds):
    """Our four checks on the same seeds, from the threshold sweep, with the real region readings they threw away."""
    rows = [row for row in report_threshold.load() if float(row["z"]) == 3.0 and int(row["seed"]) in seeds]
    image, curves, voltage, masks = threshold_sweep.sample()
    regions = 0
    for row in rows:
        if int(row["false_alarms"]):  # only these scans threw away a real reading: run them again to see where
            twin = ArtifactTwin(ArrayTwin(image, curves, voltage), rate=0.05, seed=int(row["seed"]))
            run = run_checked(twin, measure_property, row["strategy"], n_seed=10, budget=40, seed=int(row["seed"]))
            regions += sum(d == "artifact" and kind is None and any(m[r, c] for m in masks.values())
                           for d, (r, c, kind) in zip(run.decisions, twin.log))
    return rows, {"caught": sum(int(r["caught"]) for r in rows), "thrown": sum(int(r["false_alarms"]) for r in rows), "regions": regions}


def choose(rows):
    """Seeds 0-19 only: catch as many artifacts as our checks did, with the input that throws the fewest real readings away."""
    wanted = checks(threshold_sweep.FIRST_SEEDS)[1]["caught"]
    options = []
    for name in INPUTS:
        first = [row for row in rows if row["input"] == name and int(row["seed"]) in threshold_sweep.FIRST_SEEDS]
        limit = needed_limit(first, wanted)
        if limit is not None:
            options.append((at_limit(first, limit)["thrown"], name, limit))
    return min(options)[1:]


def shoots_up():
    """Recorded curves whose current more than triples between 1.05 V and 1.25 V (True per pixel)."""
    curves, voltage = threshold_sweep.sample()[1:3]
    at = lambda volt: curves[..., np.abs(voltage - volt).argmin()]
    return at(1.25) / np.maximum(at(1.05), 1e-15) > 3


def artifact_sizes(n=300):
    """How much the mapped number (log10 of the current) differs between pixels (SD), and the median change by each artifact."""
    curves, rng = threshold_sweep.sample()[1], np.random.default_rng(0)
    values = np.array([[measure_property(curve) for curve in row] for row in curves])
    change = {}
    for kind in ARTIFACT_KINDS:
        picks = rng.integers(0, values.shape, size=(n, 2))
        change[kind] = float(np.median([abs(measure_property(corrupt(curves[r, c], kind, rng)) - values[r, c]) for r, c in picks]))
    return float(values.std()), change


def figure(rows, ours):
    """Artifacts caught against real readings lost: one line per input (every limit), one point per version of our checks."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    one = [row for row in rows if row["input"] == CHOSEN]
    added, right = sum(len(row["artifacts"]) for row in one), 1000
    for name, (label, colour, shift) in SHOWN.items():
        group = [row for row in rows if row["input"] == name]
        line = [at_limit(group, limit) for limit in range(1000, LOWEST - 1, -1)]
        x, y = np.array([c["thrown"] for c in line]), np.array([100 * c["caught"] / added for c in line])
        ax.plot(x, y, color=colour, linewidth=2)
        ax.annotate(label, (right, np.interp(right, x, y)), xytext=(-4, shift), textcoords="offset points", ha="right", color=INK, fontsize=9)
    now = at_limit(one, LIMIT)
    alone = {key: sum(int(row[f"{key}_shape"]) for row in one) for key in ("caught", "thrown")}
    for point, label, marker, colour, shift in (
            (ours, "our four checks", "D", INK, (8, -4)), (alone, "our shape check alone", "o", INK, (-2, 9)),
            (now, "limit chosen on seeds 0-19", "o", SHOWN[CHOSEN][1], (6, -15))):
        at = (point["thrown"], 100 * point["caught"] / added)
        ax.scatter(*at, s=64, color=colour, marker=marker, edgecolor="white", linewidth=1, zorder=3, clip_on=False)
        ax.annotate(label, at, xytext=shift, textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlim(0, right); ax.set_ylim(0, 106)
    ax.set_xlabel(f"Real readings thrown away, in {len(one)} scans")
    ax.set_ylabel("Added artifacts caught (%)")
    ax.set_title("Our checks lose fewer real readings than an isolation forest", loc="left", color=INK, fontsize=11)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    return fig


def report():
    rows = load()
    if choose(rows) != (CHOSEN, LIMIT):
        raise ValueError(f"seeds 0-19 choose {choose(rows)}; set CHOSEN and LIMIT to that and run all scans again")
    by_seed, say = report_threshold.by_seed, lambda values: "{:+.3f} ± {:.3f}".format(*report_threshold.mean_se(values))
    for title, seeds in (("First seeds (0-19), used to choose the input and the limit", threshold_sweep.FIRST_SEEDS),
                         ("Fresh seeds (100-199), the result", threshold_sweep.FRESH_SEEDS)):
        here = {name: [row for row in rows if row["input"] == name and int(row["seed"]) in seeds] for name in INPUTS}
        one, (ours, sums) = here[CHOSEN], checks(seeds)
        added, mine = sum(len(r["artifacts"]) for r in one), by_seed(ours, report_threshold.map_error)
        plain = by_seed(one, lambda r: float(r["plain_error"]))
        print(f"\n{title}: {len(one)} scans, {added} added artifacts, {50 * len(one) - added} real readings, "
              f"{sum(len(r['regions']) for r in one)} of them in one of the three regions\n")
        print("| Method | Artifacts caught | Real readings thrown away | of them in one of the three regions | Map error | Against no checks | Against our checks |")
        print("|---|---|---|---|---|---|---|")

        def line(words, group, rule):
            caught, thrown, regions = (sum(int(row[f"{what}_{rule}"]) for row in group) for what in ("caught", "thrown", "thrown_regions"))
            error = by_seed(group, lambda r: float(r[f"error_{rule}"]))
            print(f"| {words} | {caught} ({caught / added:.0%}) | {thrown} | {regions} | {error.mean():.3f} | {say(error - plain)} | {say(error - mine)} |")

        print(f"| No checks | 0 | 0 | 0 | {plain.mean():.3f} | - | {say(plain - mine)} |")
        for name, group in here.items():
            for rule in RULES:
                if rule != "limit" or name == CHOSEN:
                    line(f"{name}, {rule}", group, rule)
        line("Our shape check alone", one, "shape")
        print(f"| Our four checks | {sums['caught']} ({sums['caught'] / added:.0%}) | {sums['thrown']} | {sums['regions']} | {mine.mean():.3f} | {say(mine - plain)} | - |")
        perfect = by_seed(one, lambda r: float(r["error_perfect"]))
        print(f"| Removing exactly the added artifacts | {added} (100%) | 0 | 0 | {perfect.mean():.3f} | {say(perfect - plain)} | {say(perfect - mine)} |\n")
        for name, group in here.items():
            limit = needed_limit(group, sums["caught"])
            print(f"{name}: to catch as many as our four checks on these scans, limit {limit}: {limit and at_limit(group, limit)}")
        print("\nMap error against our four checks, by strategy:")
        for strategy in STRATEGIES:
            mine_here = by_seed([r for r in ours if r["strategy"] == strategy], report_threshold.map_error)
            group = [r for r in one if r["strategy"] == strategy]
            print(f"{strategy}: ours {mine_here.mean():.3f};", "; ".join(
                f"{words} {say(by_seed(group, lambda r: float(r[key])) - mine_here)}"
                for words, key in (("forest", "error_limit"), ("shape check alone", "error_shape"), ("perfect removal", "error_perfect"))))
        lost = Counter(tuple(map(int, p.split(":"))) for r in one for p in r["lost_pixels"].split())
        steep = shoots_up()
        print(f"\nThe forest lost {sum(lost.values())} real readings on {len(lost)} pixels, {sum(n for p, n in lost.items() if steep[p])} of them curves "
              f"that shoot up ({steep.sum()} of {steep.size} recorded curves do); most often {lost.most_common(3)}")
    spread, change = artifact_sizes()
    print(f"\nThe mapped number differs by {spread:.2f} between pixels (SD); median change by an artifact:",
          ", ".join(f"{kind} {size:.2f}" for kind, size in change.items()))
    figure([row for row in rows if int(row["seed"]) in threshold_sweep.FRESH_SEEDS], sums).savefig(ROOT / "results" / "isolation.png", dpi=150)
    print("\nwrote results/isolation.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", action="store_true"); parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--first-only", action="store_true", help="only seeds 0-19, to choose the input")
    args = parser.parse_args()
    if args.report:
        report()
    else:
        seeds = threshold_sweep.FIRST_SEEDS if args.first_only else (*threshold_sweep.FIRST_SEEDS, *threshold_sweep.FRESH_SEEDS)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = [row for rows in pool.map(trial, [(s, seed) for s in STRATEGIES for seed in seeds]) for row in rows]
        with FILE.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=results[0], lineterminator="\n")
            writer.writeheader(); writer.writerows(results)
        print(len(results), "rows written to", FILE.name)
