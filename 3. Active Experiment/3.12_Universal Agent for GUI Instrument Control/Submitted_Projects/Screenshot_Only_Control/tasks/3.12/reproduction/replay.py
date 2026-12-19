#!/usr/bin/env python3
"""Offline replay for task 3.12 (screenshot-only microscope control, simulated GUIs).

Run:  python3 replay.py        (no arguments; works from any working directory)

Recomputes the local-harness aggregate scores from the compact recorded numeric rows in
evidence/rows.json, after verifying that file against a pinned SHA-256. Standard library only,
Python 3.10+. It never starts a simulator, never loads the detector and uses no network.
Checks use explicit tests, not `assert`, so they also hold under `python -O`.
"""
import hashlib
import json
import sys
from pathlib import Path

ROWS_SHA256 = "f7ca70b624897ce9557e711bb01d132dc957dd39287e84f977f3fba4e04881c5"
TOL = 1e-12
GUIS = ("tem300", "tem200", "sem")
# 6-decimal values the task is expected to report (local organizer harness, seed 2026).
WANT = {
    1: {"score": 0.994845, "parse": 0.954433, "per_gui": {"tem300": 0.989339, "tem200": 0.997678, "sem": 0.997519}},
    2: {"score": 0.997324, "parse": 0.976733, "per_gui": {"tem300": 0.997356, "tem200": 0.997061, "sem": 0.997556}},
}
# Seed 828-831 version-selection statistics (6 decimals) and thresholds.
SEL = {"a": 0.746883, "b": 0.986112, "l2": 0.992642}
THRESH = {1: 0.972, 2: 0.983}


def fail(msg):
    print("FAIL: " + msg, file=sys.stderr)
    sys.exit(1)


def need(cond, msg):
    if not cond:
        fail(msg)


def mean(v):
    return sum(v) / len(v)


def close(a, b, tol=TOL):
    return abs(a - b) <= tol


def r6(x):
    return round(x, 6)


def gui_means(rows):
    out = {}
    for g in GUIS:
        v = [r[5] for r in rows if r[0] == g]
        out[g] = mean(v) if v else 0.0  # a GUI that never ran counts as zero, as in the harness composite
    return out


def load():
    path = Path(__file__).resolve().parent / "evidence" / "rows.json"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        fail("cannot read evidence/rows.json: %s" % exc.__class__.__name__)
    got = hashlib.sha256(raw).hexdigest()
    need(got == ROWS_SHA256, "evidence/rows.json SHA-256 mismatch (tampered or wrong file): %s" % got)
    try:
        doc = json.loads(raw.decode("utf-8"))
    except ValueError:
        fail("evidence/rows.json is not valid JSON")
    need(isinstance(doc, dict) and doc.get("schema") == "repro312-rows-v1", "unexpected schema")
    return doc, got


def check_rows(run):
    for r in run["rows"]:
        need(isinstance(r, list) and len(r) == 6 and r[0] in GUIS and isinstance(r[4], str), "malformed row in " + run["id"])
        v = r[5]
        need(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1, "bad score in " + run["id"])
        if r[4] != "parse_gui":
            need(v in (0, 1), "non-binary action score in " + run["id"])


def aggregate(run):
    rows = run["rows"]
    pg = gui_means(rows)
    parse = [r[5] for r in rows if r[4] == "parse_gui"]
    return {"per_gui": pg, "score": mean(list(pg.values())), "parse": mean(parse) if parse else None}


def main():
    doc, digest = load()
    runs = {r["id"]: r for r in doc["runs"]}
    need(len(runs) == len(doc["runs"]) == 11, "expected 11 distinct runs")
    need(sum(len(r["rows"]) for r in doc["runs"]) == 520, "expected 520 rows in total")
    for run in runs.values():
        check_rows(run)
    agg = {rid: aggregate(r) for rid, r in runs.items()}

    # 1. Recorded results vs recomputation, every run that has a saved result.
    for rid, run in runs.items():
        rec = run["recorded"]
        if rec is None:
            continue
        a = agg[rid]
        need(close(a["score"], rec["score"]), "composite differs from saved result in " + rid)
        need(a["parse"] is None or close(a["parse"], rec["parse_score"]) or rid.endswith("sem_only"), "parse differs in " + rid)
        for g, v in rec["per_gui"].items():
            need(close(a["per_gui"][g], v), "GUI mean differs from saved result: %s %s" % (rid, g))

    # 2. Seed 2026 official runs.
    print("Task 3.12 offline replay - local organizer harness, seed 2026 (simulated GUIs only)")
    print("rows.json SHA-256 verified: " + digest)
    for lvl in (1, 2):
        run = runs["official_seed2026_L%d" % lvl]
        need(run["exit_code"] == 0 and run["seed"] == 2026 and run["level"] == lvl, "official run metadata")
        rows = run["rows"]
        need(len(rows) == 52, "official L%d: expected 52 scored rows" % lvl)
        parse = [r for r in rows if r[4] == "parse_gui"]
        acts = [r for r in rows if r[4] != "parse_gui"]
        need(len(parse) == 6 and len(acts) == 46, "official L%d: expected 6 parse rows and 46 actions" % lvl)
        need(all(r[5] == 1 for r in acts), "official L%d: an action did not pass" % lvl)
        need({g: sum(1 for r in rows if r[0] == g) for g in GUIS} == {"tem300": 18, "tem200": 18, "sem": 16}, "rows per GUI")
        need(len({(r[0], r[1]) for r in rows}) == 6, "official L%d: expected 6 layouts" % lvl)
        a, w = agg[run["id"]], WANT[lvl]
        need(r6(a["score"]) == w["score"], "L%d composite %.6f != %.6f" % (lvl, a["score"], w["score"]))
        need(r6(a["parse"]) == w["parse"], "L%d parse score" % lvl)
        for g in GUIS:
            need(r6(a["per_gui"][g]) == w["per_gui"][g], "L%d %s mean" % (lvl, g))
        print("L%d composite %.6f (%.16f) | parse %.6f | TEM300 %.6f TEM200 %.6f SEM %.6f | actions %d/%d | scored rows %d"
              % (lvl, a["score"], a["score"], a["parse"], *[a["per_gui"][g] for g in GUIS], len(acts), len(acts), len(rows)))

    # 3. Seed 828-831 version-selection statistics, both seed-828 Level 1 treatments.
    def level_mean(items):
        per = {g: mean([x[g] for x in items]) for g in GUIS}
        return mean(list(per.values())), per

    zero = dict.fromkeys(GUIS, 0.0)
    full = runs["dev_s828_L1_full"]
    need(full["exit_code"] == 1 and full["recorded"] is None, "seed-828 L1 full run should be the crashed run")
    need(len(full["rows"]) == 36 and all(r[0] != "sem" for r in full["rows"]), "seed-828 L1 crash: expected 36 TEM rows, no SEM row")
    others = [agg["dev_s%d_L1" % s]["per_gui"] for s in (829, 830, 831)]
    tem_only = gui_means(full["rows"])
    sem_run = runs["dev_s828_L1_sem_only"]
    need(sem_run["exit_code"] == 0 and len(sem_run["rows"]) == 16 and {r[0] for r in sem_run["rows"]} == {"sem"}, "SEM-only run shape")
    new = dict(tem_only, sem=gui_means(sem_run["rows"])["sem"])
    a_val, _ = level_mean([zero] + others)
    b_val, _ = level_mean([new] + others)
    l2_val, _ = level_mean([agg["dev_s%d_L2" % s]["per_gui"] for s in (828, 829, 830, 831)])
    need(r6(a_val) == SEL["a"] and r6(b_val) == SEL["b"] and r6(l2_val) == SEL["l2"], "seed 828-831 statistics differ from the expected values")
    need(not a_val >= THRESH[1] and b_val >= THRESH[1] and l2_val >= THRESH[2], "threshold outcomes differ")
    need(close(agg["dev_s828_L1_sem_only"]["score"], mean([0.0, 0.0, new["sem"]])) and round(new["sem"], 7) == 0.9973375, "SEM-only run mean")
    print("Seed 828-831 version selection (development, not the official seed):")
    print("  Level 1, full seed-828 run counted as zero:                        %.6f  (threshold %.3f: not reached)" % (a_val, THRESH[1]))
    print("  Level 1, original seed-828 TEM rows + separate SEM-only run:       %.6f  (threshold %.3f: reached)" % (b_val, THRESH[1]))
    print("  Level 2, all four runs:                                            %.6f  (threshold %.3f: reached)" % (l2_val, THRESH[2]))
    print("  Seed-828 L1 stopped with exit 1 after 36 TEM rows; SEM-only continuation (16 rows, SEM mean %.7f) used a different" % new["sem"])
    print("  random-stream position, so its magnifications and call sequences may differ from a full run. Both numbers must be quoted.")
    fails = [(r["id"], x[0], x[1], x[4]) for r in doc["runs"] for x in r["rows"] if x[4] != "parse_gui" and x[5] == 0]
    need(len(fails) == 3, "expected exactly 3 failed development actions")
    print("  Failed actions retained in the development rows (run, GUI, layout, task): " + "; ".join("%s %s %s %s" % f for f in fails))
    print("PASS")
    print("Scope: arithmetic replay of saved per-row scores from the local organizer harness (Mac mini, one run per level, 17 Dec 2026).")
    print("Not re-run: simulators, detector, OCR, controller. Not shown: arguments, screenshots, weights, original logs, fresh-install")
    print("reproduction, physical-instrument performance, matched baseline. The SHA-256 check detects accidental or naive edits of the")
    print("rows file only; it does not authenticate the rows against the original logs, whose digests are listed in evidence/source-digests.json.")


if __name__ == "__main__":
    main()
