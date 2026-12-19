"""Count the scans of the AI agent against our fixed rules on the same simulated scans.

    python scripts/agent_report.py              # plays every saved scan back, writes results/agent.csv (under a minute)
    python scripts/agent_report.py --report     # the tables of docs/agent.md

The fixed rules are the four checks of src/novelty.py with the adaptive visits of src/transfer.py and spread sampling. No AI is called here.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import agent_microscope as scope
from novelty import run_checked
from transfer import DriftGuard

FILE = ROOT / "results" / "agent.csv"
FIRST, NEW = range(1, 13), range(13, 37)  # 1-12: first instructions; 13-36: one more sentence, all scans new
MORE = range(1000, 1200)  # only the fixed rules, to see whether 24 scans are typical for them
NAMES = {"agent": "AI agent", "rules": "Our fixed rules"}


def count(kinds, out, reference, novel, sites, onset, masks):
    """One scan as counts. `kinds`: the artifact added to each reading, or None. `out`: readings not used for the map, for any reason.

    `reference`: visits that only check the instrument; they are not counted. "before": only readings from before the tip became weak.
    """
    added = np.array([kind is not None for kind in kinds])
    planned = np.array([kind in scope.ARTIFACT_KINDS for kind in kinds])
    out, novel, counted = np.array(out, bool), np.array(novel, bool), ~np.array(reference, bool)
    weak = np.arange(1, len(kinds) + 1) >= (onset or len(kinds) + 1)
    inside = np.array([any(mask[tuple(site)] for mask in masks.values()) for site in sites])
    row = {}
    for name, group in (("planned", added & planned), ("other", added & ~planned)):
        for when, now in (("", counted), ("_before", counted & ~weak)):
            row[f"{name}_caught{when}"], row[f"{name}{when}"] = int((out & group & now).sum()), int((group & now).sum())
    real, dull = counted & ~added & ~weak, counted & ~added & weak
    row.update(real_lost=int((out & real).sum()), real=int(real.sum()), weak_kept=int((~out & dull).sum()), weak=int(dull.sum()),
               regions=sum(any(novel[k] and not added[k] and mask[tuple(site)] for k, site in enumerate(sites)) for mask in masks.values()),
               novel_elsewhere=int((novel & ~inside).sum()))
    for kind in scope.KINDS:
        hit = np.array([k == kind for k in kinds]) & counted
        row[f"{kind}: caught"], row[f"{kind}: added"] = int((out & hit).sum()), int(hit.sum())
    return row


def agent(number):
    """The saved scan of the agent, played back. "shape_ok": artifacts of the five other kinds that our shape check calls ok."""
    scan = scope.Scan(number)
    n, kept = len(scan.values), scan.kept()
    spectra = scan.twin.full_spectra_for_scoring()
    truth = np.array([scan.prop(spectra[r, c]) for r, c in scan.coords])
    error = np.sqrt(np.mean((scan.predict()[0] - truth) ** 2)) / np.std(truth)
    kinds = [kind for *_, kind in scan.twin.log]
    passed = [k for k, kind in enumerate(kinds) if kind in scope.NEW_KINDS and scope.check_shape(scan.curves[k]) is None]
    row = {"scan": number, "who": "agent", "weak_from": scan.onset, "said_weak": int(scan.state["weak_from"] is not None),
           "said_weak_from": scan.state["weak_from"], "measured": n, "map_error": round(float(error), 7), "lost_at_stop": 0,
           "shape_ok_caught": sum(k not in kept for k in passed), "shape_ok": len(passed)}
    row.update(count(kinds, [k not in kept for k in range(n)], [False] * n,
                     [scan.label(k) == "novelty" for k in range(n)], scan.state["sites"], scan.onset, scan.masks))
    return {key: "" if value is None else value for key, value in row.items()}


def rules(number):
    """Our fixed rules on the same scan: same faults, same first ten sites, same 50 measurements."""
    seed, onset, twin, masks, prop = scope.scene(number)
    guard = DriftGuard()
    run = run_checked(twin, prop, "spread", n_seed=scope.SEEDS, budget=scope.TOTAL - scope.SEEDS, seed=seed, guard=guard)
    kinds = [kind for *_, kind in twin.log]
    at_stop = sum(decision == "quarantine" and kind is None and k + 1 < (onset or len(kinds) + 1)
                  for k, (decision, kind) in enumerate(zip(run.decisions, kinds)))
    row = {"scan": number, "who": "rules", "weak_from": onset, "said_weak": int(bool(guard.alarm or guard.warning)), "said_weak_from": None,
           "measured": len(kinds), "map_error": round(float(run.rmse / np.std(run.truth)), 7), "lost_at_stop": at_stop,
           "shape_ok_caught": None, "shape_ok": None}
    row.update(count(kinds, ~run.used, [role == "reference" for role in run.roles], [d == "novelty" for d in run.decisions],
                     run.measured, onset, masks))
    return {key: "" if value is None else value for key, value in row.items()}


# ---------------------------------------------------------------------------------------------------- the report

def load():
    with FILE.open(newline="") as handle:
        return list(csv.DictReader(handle))


def pick(rows, who, scans):
    return [row for row in rows if row["who"] == who and int(row["scan"]) in scans]


def column(rows, key):
    return np.array([float(row[key]) for row in rows])


def table(rows, scans):
    """The agent and the rules side by side, one line per question."""
    groups = [pick(rows, who, scans) for who in NAMES]
    share = lambda part, whole: [f"{column(g, part).sum():.0f} of {column(g, whole).sum():.0f}" for g in groups]
    total = lambda key: [f"{column(g, key).sum():.0f}" for g in groups]
    is_weak = [np.array([row["weak_from"] != "" for row in g]) for g in groups]
    said = lambda weak: [f"{column(g, 'said_weak')[w == weak].sum():.0f} of {(w == weak).sum()}" for g, w in zip(groups, is_weak)]
    error = lambda weak: [f"{column(g, 'map_error')[w == weak].mean():.3f}" for g, w in zip(groups, is_weak)]
    lines = [("Artifacts caught, the four kinds our shape check was written for", share("planned_caught", "planned")),
             ("**Artifacts caught, five other kinds**", [f"**{cell}**" for cell in share("other_caught", "other")]),
             ("The same, only before the tip became weak", share("other_caught_before", "other_before")),
             ("Real readings thrown away, before the tip became weak", share("real_lost", "real")),
             ("Readings of the weak tip left in the map", share("weak_kept", "weak")),
             ("Weak tip noticed", said(True)), ("False alarm with a healthy tip", said(False)),
             ("Map error, healthy tip", error(False)), ("Map error, weak tip", error(True)),
             (f"Regions with a novelty call, of {3 * len(scans)}", total("regions")), ("Novelty calls elsewhere", total("novel_elsewhere")),
             ("Measurements used per scan", [f"{column(g, 'measured').mean():.0f}" for g in groups])]
    head = [f"| Scans {scans[0]}-{scans[-1]} | " + " | ".join(NAMES.values()) + " |", "|---|---|---|"]
    return "\n".join(head + [f"| {name} | " + " | ".join(cells) + " |" for name, cells in lines])


def kinds_table(rows, scans):
    cells = lambda who: [f"{column(pick(rows, who, scans), f'{kind}: caught').sum():.0f} of "
                         f"{column(pick(rows, who, scans), f'{kind}: added').sum():.0f}" for kind in scope.KINDS]
    head = ["| Kind | " + " | ".join(NAMES.values()) + " |", "|---|---|---|"]
    return "\n".join(head + [f"| {kind.capitalize()} | {a} | {b} |" for kind, a, b in zip(scope.KINDS, *map(cells, NAMES))])


def ranges(rows, scans, draws=10000):
    """95% ranges of agent minus rules, from drawing whole scans again with replacement."""
    ours = {who: pick(rows, who, scans) for who in NAMES}
    rng, out = np.random.default_rng(0), {}
    again = rng.integers(len(scans), size=(draws, len(scans)))
    for name, part, whole in (("five other kinds caught", "other_caught", "other"), ("four planned kinds caught", "planned_caught", "planned"),
                              ("real readings thrown away", "real_lost", "real")):
        a, b = (column(ours[who], part)[again].sum(1) / np.maximum(column(ours[who], whole)[again].sum(1), 1) for who in NAMES)
        out[name] = np.percentile(100 * (a - b), [2.5, 97.5])
    for name, weak in (("map error, healthy tip", False), ("map error, weak tip", True)):
        use = np.array([(row["weak_from"] != "") == weak for row in ours["agent"]])
        change = (column(ours["agent"], "map_error") - column(ours["rules"], "map_error"))[use]
        out[name] = np.percentile(change[rng.integers(len(change), size=(draws, len(change)))].mean(1), [2.5, 97.5])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", action="store_true"); parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.report:
        saved = load()
        for scans in (NEW, FIRST):
            print(f"\n{table(saved, scans)}\n\n{kinds_table(saved, scans)}\n\nAgent minus rules, 95% ranges (percentage points, then map error):")
            for name, (low, high) in ranges(saved, scans).items():
                print(f"  {name}: {low:+.3f} to {high:+.3f}")
            print("  weak from, true / agent:", [(int(r["weak_from"]), int(r["said_weak_from"])) for r in pick(saved, "agent", scans) if r["weak_from"]])
        more = pick(saved, "rules", MORE)
        new = pick(saved, "agent", NEW)
        print(f"\nScans 13-36, five other kinds: our shape check calls {column(new, 'shape_ok').sum():.0f} of them ok; the agent caught "
              f"{column(new, 'shape_ok_caught').sum():.0f} of those")
        print(f"\nOnly the fixed rules, {len(more)} more scans: " + ", ".join(
            f"{part} {column(more, part).sum():.0f} of {column(more, whole).sum():.0f}"
            for part, whole in (("planned_caught", "planned"), ("other_caught", "other"), ("real_lost", "real"))))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = [*pool.map(agent, (*FIRST, *NEW)), *pool.map(rules, (*FIRST, *NEW, *MORE))]
        with FILE.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=results[0], lineterminator="\n")
            writer.writeheader(); writer.writerows(results)
        print(len(results), "rows written to", FILE.name)
