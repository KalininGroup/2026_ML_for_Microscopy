"""Offline checks on scheduled forecasts. No fitting, synthetic draws or trial records."""
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "holography" / "stopping"
LAWS = {"official", "steady", "smooth", "episode", "startup", "oscillatory", "hinge", "damage"}
HASHES = {
    "fit-counts.csv": "6d5e02150f565b9c84b9ecfc854d8481aeaaab65deb56b88e35c9139e72885e3",
    "cutoffs.csv": "9398b660d829912132e33f1b270e0e223b727dc8fe2749db2974d8da22cd038e",
    "audit.csv": "341c368a602609c14a9ee75a1ba7398da69f660085286537a26046dacc6e0466",
    "decisions.csv": "03ed908946676a600f6a6d378b940552517e013c1245a76993d2735a2c6fbcaa",
    "quadratic.json": "443103b6940b399120e57da073560b2e6cee11bf99393dae3ff60308b59efb43",
    "tree.json": "2308177706e30dd5c181e9ab971de657073649c727e07386301e1ff002c99fe3",
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(name):
    path = (HERE if name.endswith(".csv") else ASSETS) / name
    require(path.is_file() and not path.is_symlink(), f"Missing or linked {name}")
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == HASHES[name], f"Changed {name}")
    if name.endswith(".csv"):
        return list(csv.DictReader(io.StringIO(payload.decode("utf-8"))))
    return json.loads(payload)


def cdf(k, n, p):
    """Binomial lower tail for the small probabilities and counts in these tables."""
    require(0 <= k < n and 0 < p < 1, "Invalid binomial arguments")
    term = math.exp(n * math.log1p(-p))
    total = term
    for j in range(k):
        term *= (n - j) * p / ((j + 1) * (1 - p))
        total += term
    return total


def check_models():
    tree, quad = read("tree.json"), read("quadratic.json")
    fits = read("fit-counts.csv")
    require([r["look"] for r in fits] == ["4", "8"], "Expected two training summaries")
    notes = ["Scheduled fits, shared pool of 10,800 simulated histories"]
    for r in fits:
        look = r["look"]
        a, b = tree[look], quad[look]
        require(r["checkpoint_sha256"] == a["source"], "Tree checkpoint mismatch")
        require(len(a["trees"]) == 100, "Incorrect number of trees")
        require(all(len(b[k]) == 15 for k in ("center", "scale"))
                and all(len(b[k]) == 135 for k in ("coef", "mean2", "scale2")),
                "Quadratic feature dimensions disagree")
        n, positive = int(r["unqualified"]), int(r["eventual_qualifiers"])
        require(0 < positive <= n <= 10800, "Training counts disagree")
        notes.append(f"After {look} pairs, {n:,} still unqualified, {positive:,} eventual qualifiers.")

    cuts = read("cutoffs.csv")
    require(len(cuts) == 16, "Expected sixteen per-condition cutoffs")
    for name, threshold in (("compact", tree["threshold"]), ("quadratic", quad["cutoff"])):
        rows = [r for r in cuts if r["method"] == name]
        require({r["law"] for r in rows} == LAWS, f"Missing calibration condition for {name}")
        for r in rows:
            rank, n = int(r["rank"]), int(r["n"])
            require(r["cadence"] == "scheduled" and r["h"] == "64" and n <= 3600,
                    "Wrong calibration schedule")
            # Largest rank whose lower binomial tail through rank-1 is at most 10%.
            require(cdf(rank - 1, n, .01) <= .10 < cdf(rank, n, .01), "Wrong cutoff rank")
        binding = min(rows, key=lambda r: float(r["cut"]))
        require(float(binding["cut"]) == threshold
                and all(float(r["selected"]) == threshold for r in rows), f"{name} cutoff mismatch")
        notes.append(f"{name} cutoff {threshold} from {binding['law']}, "
                     f"rank {binding['rank']} of {binding['n']}.")
    return notes


def check_selection():
    decisions, audit = read("decisions.csv"), read("audit.csv")
    methods = ("wait", "blackout", "quadratic", "depth4", "compact", "previous")
    options = set(itertools.product(("scheduled", "fine"), ("64", "80", "96"), methods))
    require(len(decisions) == len(options) == 36 and len(audit) == 36 * 9, "Incomplete audit")
    approved = {"scheduled": [], "fine": []}
    primary = {"scheduled": [], "fine": []}
    for d in decisions:
        key = (d["cadence"], d["h"], d["method"])
        require(key in options and d["policy"] == "-".join(key), "Duplicate or invalid policy")
        options.remove(key)
        rows = [r for r in audit if r["policy"] == d["policy"] and r["law"] != "all"]
        require(len(rows) == 8 and {r["law"] for r in rows} == LAWS, "Incomplete audit strata")
        for r in rows:
            require((r["cadence"], r["h"], r["method"]) == key, "Policy labels disagree")
            n, issued, eligible, lost, bad = (int(r[k]) for k in
                                              ("trials", "issued", "eligible", "losses", "bad"))
            require(n == 4000 and 0 < issued <= eligible <= n and lost == eligible - issued,
                    "Audit counts disagree")
            require(math.isclose(float(r["coverage"]), issued / n)
                    and math.isclose(float(r["risk"]), bad / issued),
                    "Incorrect historical coverage or vulnerability denominator")
            for k, denominator, limit in ((lost, eligible, "lost_upper"), (bad, issued, "risk_upper")):
                # Verify each stored exact upper bound by substituting it into its defining CDF.
                require(math.isclose(cdf(k, denominator, float(r[limit])), .05 / 36,
                                     rel_tol=1e-9), f"Invalid {limit} for {d['policy']}")
        loss, risk = (max(float(r[k]) for r in rows) for k in ("lost_upper", "risk_upper"))
        require(loss == float(d["lost_upper"]) and risk == float(d["risk_upper"]),
                "Worst-condition bounds disagree")
        passed = loss <= .02 and risk <= .05
        require(d["approved"] == str(passed), "Audit decision disagrees")
        if passed and d["method"] == "compact":
            approved[d["cadence"]].append(int(d["h"]))
        if d["primary"] == "True":
            require(d["method"] == "compact", "Unexpected primary")
            primary[d["cadence"]].append(int(d["h"]))
    for schedule in approved:
        require(primary[schedule] == [min(approved[schedule])], "Selection disagrees")
    return f"36 options checked in 8 conditions each. Scheduled Compact selected {primary['scheduled'][0]}."


if __name__ == "__main__":
    try:
        print(*check_models(), check_selection(), sep="\n")
        print("PASS saved cutoff ranks, model files and audit bounds. No refitting.")
    except (OSError, ValueError, KeyError, csv.Error, ZeroDivisionError) as exc:
        sys.exit(f"Forecast check failed. {exc}")
