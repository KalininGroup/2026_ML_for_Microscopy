#!/usr/bin/env python3
"""Offline replay for task 3.6 (nanotube diameter distributions, simulation only).

Run:  python3 replay.py        (no arguments; works from any working directory)

Recomputes the public-replay comparison statistics from the 25 saved per-specimen errors in
evidence/rows.json, after verifying that file against a pinned SHA-256. Standard library only,
Python 3.10+. No simulator, scorer, specimens or network. Checks are explicit tests (not `assert`),
so they also hold under `python -O`.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

ROWS_SHA256 = "63e71ede6e3f6a3fbe6b6b05e3e2078ac66b1ca6c465361167b3be177a51f140"
TOL = 1e-9
NAMES = ["S%d" % i for i in range(1, 26)]


def fail(msg):
    print("FAIL: " + msg, file=sys.stderr)
    sys.exit(1)


def need(cond, msg):
    if not cond:
        fail(msg)


def mean(v):
    return sum(v) / len(v)


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def sd(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def close(a, b, tol=TOL):
    return abs(a - b) <= tol


def paired(first, second):
    """Reduction first - second (positive = second better), counts, standard error."""
    d = [a - b for a, b in zip(first, second)]
    return {"gain": mean(d), "se": sd(d) / math.sqrt(len(d)), "median": median(d),
            "better": sum(1 for x in d if x > 1e-12), "worse": sum(1 for x in d if x < -1e-12), "n": len(d), "d": d}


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
    need(isinstance(doc, dict) and doc.get("schema") == "repro36-rows-v1", "unexpected schema")
    return doc, got


def main():
    doc, digest = load()
    e = doc["replay_errors_nm"]
    need(e["names"] == NAMES, "specimen names are not S1..S25")
    cols = {k: e[k] for k in ("log_rule", "v1", "v2_post_hoc")}
    for k, c in cols.items():
        need(len(c) == 25 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x < 5 for x in c), "bad error column " + k)
    log, v1, v2 = cols["log_rule"], cols["v1"], cols["v2_post_hoc"]
    sv = doc["saved_replay_summary"]

    print("Task 3.6 offline replay - public simulated specimens, organizer scorer errors as saved (nm, lower is better)")
    print("rows.json SHA-256 verified: " + digest)
    print("%-4s %9s %9s %9s   %s" % ("", "log rule", "v1", "v2 (post hoc)", "v1 vs log"))
    for i, nme in enumerate(NAMES):
        print("%-4s %9.3f %9.3f %9.3f   %s" % (nme, log[i], v1[i], v2[i], "better" if v1[i] < log[i] else "WORSE"))

    # Means and medians against saved summary and reported headline.
    for key, col, want in (("log", log, 0.430), ("v1", v1, 0.152), ("v2", v2, 0.169)):
        need(close(mean(col), sv["mean"][key]) and close(median(col), sv["median"][key]), "mean/median of %s differs from the saved summary" % key)
        need(round(mean(col), 3) == want, "%s mean does not round to %.3f" % (key, want))
    # Paired comparisons.
    p1, p2, p21 = paired(log, v1), paired(log, v2), paired(v1, v2)
    for tag, p, s in (("v1_over_log", p1, sv["v1_over_log"]), ("v2_over_log", p2, sv["v2_over_log"]), ("v2_over_v1", p21, sv["v2_over_v1"])):
        need(close(p["gain"], s["gain"]) and close(p["se"], s["se"]) and close(p["median"], s["median"]), tag + " statistics differ from the saved summary")
        need((p["better"], p["worse"], p["n"]) == (s["better"], s["worse"], s["n"]), tag + " win/loss counts differ")
    need((p1["better"], p1["worse"]) == (19, 6) and (p2["better"], p2["worse"]) == (17, 8) and round(p1["gain"], 3) == 0.277, "headline counts or gain differ")
    losses = [n for n, d in zip(NAMES, p1["d"]) if d < 0]
    need(losses == ["S12", "S14", "S16", "S18", "S20", "S21"], "v1 losses differ")
    # Sensitivity subset without the two specimens opened in full earlier.
    keep = [i for i, n in enumerate(NAMES) if n not in ("S15", "S24")]
    sub = paired([log[i] for i in keep], [v1[i] for i in keep])
    s = sv["without_S15_S24"]
    need(len(keep) == 23 and close(mean([log[i] for i in keep]), s["log"]) and close(mean([v1[i] for i in keep]), s["v1"]) and close(sub["gain"], s["gain"]), "23-specimen subset differs")
    need((sub["better"], sub["worse"]) == (17, 6) and round(s["log"], 3) == 0.391 and round(s["v1"], 3) == 0.158, "23-specimen counts differ")
    # Concentration of the gain.
    order = sorted(range(25), key=lambda i: -p1["d"][i])[:3]
    top = [NAMES[i] for i in order]
    share = sum(p1["d"][i] for i in order) / sum(p1["d"])
    rest = mean([p1["d"][i] for i in range(25) if i not in order])
    need(top == sv["top3"] == ["S15", "S1", "S9"] and close(share, sv["top3_share"]) and close(rest, sv["v1_gain_without_best3"]), "top-3 concentration differs")
    # Saved training and sensitivity summaries: internal consistency only (rows were not saved).
    t = doc["training_27_saved_summary_200pt"]
    need(close(t["rule"]["mean"] - t["own"]["mean"], t["rule"]["gain"]) and close(t["raw"]["mean"] - t["own"]["mean"], t["raw"]["gain"]), "training gains are inconsistent with their means")
    need((round(t["own"]["mean"], 3), round(t["rule"]["mean"], 3), round(t["raw"]["mean"], 3)) == (0.172, 0.502, 0.551), "training means differ")
    se_ = doc["sensitivity_27_1000pt"]
    pos = {round(f, 2): i for i, f in enumerate(se_["off"])}
    got = {f: tuple(round(se_[k][pos[f]], 3) for k in ("rule", "v1", "v2")) for f in (1.0, 0.9, 1.1)}
    need(got == {1.0: (0.503, 0.171, 0.193), 0.9: (0.748, 0.584, 0.316), 1.1: (0.896, 0.663, 0.428)}, "sensitivity values differ")
    f = doc["reported_not_recomputable"]["fabijan_zero_image_scaling_control"]
    need(close(f["first"] - f["second"], f["reduction"], 1e-9) and (f["better"], f["worse"], f["n"]) == (15, 10, 25), "control summary inconsistent")

    print()
    print("Recomputed (25 public specimens): mean error log %.4f, v1 %.4f, v2 (post hoc) %.4f nm; medians %.3f / %.3f / %.3f."
          % (mean(log), mean(v1), mean(v2), median(log), median(v1), median(v2)))
    print("v1 vs log: mean reduction %.5f nm (SE %.4f), %d better, %d worse; v1 worse on %s. Saved bootstrap range %.3f-%.3f nm (recorded, not recomputed)."
          % (p1["gain"], p1["se"], p1["better"], p1["worse"], ", ".join(losses), sv["v1_over_log"]["lo"], sv["v1_over_log"]["hi"]))
    print("v2 (post hoc) vs log: %.5f nm, %d better, %d worse; v2 vs v1: %d better, %d worse, %d tied."
          % (p2["gain"], p2["better"], p2["worse"], p21["better"], p21["worse"], 25 - p21["better"] - p21["worse"]))
    print("Excluding S15 and S24 (opened in full earlier), n=23: log %.3f, v1 %.3f, %d better, %d worse." % (s["log"], s["v1"], sub["better"], sub["worse"]))
    print("Largest gains %s account for %.0f%% of the total; without them the mean reduction is %.3f nm." % (", ".join(top), 100 * share, rest))
    print("Largest regressions: S16 %.3f -> %.3f, S12 %.3f -> %.3f." % (log[15], v1[15], log[11], v1[11]))
    print("Sensitivity (27 training recipes, 1000-point, saved): factor 1.0 log/v1/v2 %.3f/%.3f/%.3f; coefficient 10%% high %.3f/%.3f/%.3f; 10%% low %.3f/%.3f/%.3f."
          % (*got[1.0], *got[1.1], *got[0.9]))
    print("Separate zero-image control reported by Fabijan (not recomputable, unpaired with the rows above): %.6f -> %.6f nm (-%.6f), %d better, %d worse."
          % (f["first"], f["second"], f["first"] - f["second"], f["better"], f["worse"]))
    print("PASS")
    print("Scope: arithmetic replay of 25 saved public-replay errors (simulation only; one nonblind replay; baseline and v1 both rely on the reactor-log first line")
    print("and a prior fitted after seeing all 33 training recipes; 60 s simulated microscope time per specimen). Not re-run: simulator, scorer, estimator.")
    print("Training-recipe controls, sensitivity grid and the separate control are saved summaries only. No hidden-test, real-microscope or repeatability claim.")
    print("The SHA-256 check detects edits of the rows file; it does not prove the rows equal the organizer scorer output.")


if __name__ == "__main__":
    main()
