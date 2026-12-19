#!/usr/bin/env python3
"""Replay of the recorded task 1.17 result (scramble test of candidate grain counts, AFM height maps).

Standard library only, Python 3.10+, no arguments, independent of the current directory.

  1. verifies size and SHA-256 of every file in evidence/ against digests embedded here, and
     refuses unexpected extra files or links;
  2. parses the 480 recorded synthetic trial records (240 original fixed counter, 240 supplemental
     counter) from the same bytes that were hashed, and recomputes verdict flags, per-cell rates,
     median count errors, joint successes, grainless false positives and their one-sided 95%
     upper bounds, and the shared-image-seed overlap;
  3. recomputes the measured-field support counts (phase / IAAFT / both) and the 251 candidate
     boundary survivals from recorded p and q values;
  4. prints PASS with the scope, or FAIL and exit 1.

No physical grain count or size is derived or claimed. Checks use explicit tests, never `assert`,
so they still run under `python -O`.
"""
import csv
import hashlib
import io
import json
import math
import os
import statistics
import sys

TASK = "1.17"

EVIDENCE = {
    "synthetic_trials.jsonl": (48589, "058c72d5529f83d62db4d12b8d9d5627aae074f2f3ff35ae6ea35320949cc01d"),
    "positive_control_trials.jsonl": (49046, "af5a0ed3d3c4a68efbe179a5da3fa032ec7fa1ed6e8a4bb17d9256feb6260351"),
    "synthetic_summary.csv": (517, "47d8858e7c580cd034e3e2240b1ec360e1a4790206d16674b2aca615450ec7ed"),
    "positive_control_summary.csv": (537, "2a433990c043f48810a7c88089b67cce323aa1eec57884002aa7cd90af7b05fd"),
    "measured_fields.csv": (838, "db9a98c6a849e86da5d320fc01b1aa57ee5fb6f88f20f3a06e75b6c98c93e9b3"),
    "boundary_survival.csv": (17876, "11c7718adb0d60a9dc1db1fe75ad7fe74291e261d620cba05bda380b2d98ffd6"),
    "freeze.json": (852, "46370a42325647f1e269441e14cb33972e5937a9c4a3667053a3e6bbfa9c837a"),
    "positive_control_freeze.json": (536, "892c7a135952b6ffa3114c2d86dfe1922b3cbbbe62603f86d7a019ba49b87d45"),
}

P_LIMIT = 0.025        # per-family empirical p limit, both families required
Q_LIMIT = 0.05
NEAR = 0.20            # count within 20% of known interior grain count
SURR = 40              # twins per family; minimum empirical p = 1/41
SIZES = (12, 20, 32)
CONTRASTS = (0, 0.5, 1, 2)
TRIALS = {"synthetic": range(0, 20), "positive_control": range(1, 21)}
RECORDED = {
    # headline facts from the saved evidence (OWNER_FACTS / EVIDENCE of the 1.17 package)
    "fixed": {"joint": 3, "nonzero": 180, "fp": 1, "grainless": 60, "ub": 0.077, "n20c2_near": 20, "n20c2_joint": 0},
    "supplemental": {"joint": 29, "nonzero": 180, "fp": 0, "grainless": 60, "ub": 0.049, "n20c1_joint": 13, "n20c2_joint": 15},
    "shared_image_seeds": 228,
    "measured": {"phase": 0, "iaaft": 4, "both": 0, "fields": 6, "boundaries": 251, "survivors": 0},
}


class Fail(Exception):
    pass


def check(cond, msg):
    """Explicit check (not `assert`): survives python -O."""
    if not cond:
        raise Fail(msg)


def close(a, b, tol=1e-9):
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(b))


def load_evidence(root):
    ev = os.path.join(root, "evidence")
    check(os.path.isdir(ev) and not os.path.islink(ev), "evidence/ directory missing or a link")
    check(sorted(os.listdir(ev)) == sorted(EVIDENCE), "evidence/ file set differs from manifest: %r" % (sorted(os.listdir(ev)),))
    data = {}
    for name, (size, digest) in EVIDENCE.items():
        path = os.path.join(ev, name)
        check(os.path.isfile(path) and not os.path.islink(path), name + ": not a regular file")
        with open(path, "rb") as fh:
            blob = fh.read()
        check(len(blob) == size, "%s: size %d != %d" % (name, len(blob), size))
        check(hashlib.sha256(blob).hexdigest() == digest, name + ": SHA-256 mismatch")
        data[name] = blob
    return data


def csv_rows(blob):
    return list(csv.DictReader(io.StringIO(blob.decode("utf-8"), newline="")))


def upper_bound_one_sided_95(x, n):
    """Clopper-Pearson one-sided 95% upper bound for x successes in n trials."""
    def cdf(p):  # P(X <= x)
        return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(x + 1))
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if cdf(mid) > 0.05:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def seed_of(size, contrast, trial):
    return 117000 + 1000 * size + 20 * int(100 * contrast) + trial


def analyse(name, blob, summary_blob):
    recs = [json.loads(line) for line in blob.decode("utf-8").splitlines() if line.strip()]
    check(len(recs) == 240, "%s: expected 240 records, got %d" % (name, len(recs)))
    keys = [(r["size"], r["contrast"], r["trial"]) for r in recs]
    check(len(set(keys)) == 240, name + ": duplicate size/contrast/trial keys")
    expect = {(s, c, t) for s in SIZES for c in CONTRASTS for t in TRIALS[name]}
    check(set(keys) == expect, name + ": key grid is not 3 sizes x 4 contrasts x 20 trials of the planned indices")
    cells = {}
    for r in recs:
        for k in ("phase_p", "iaaft_p", "count", "truth"):
            check(isinstance(r[k], (int, float)) and math.isfinite(r[k]), "%s: bad %s" % (name, k))
        for k in ("phase_p", "iaaft_p"):
            check(0 < r[k] <= 1 and close(r[k] * (SURR + 1), round(r[k] * (SURR + 1))), "%s: p not a multiple of 1/41" % name)
            check(r[k] >= 1 / (SURR + 1) - 1e-12, "%s: p below the 1/41 floor" % name)
        positive = r["phase_p"] <= P_LIMIT and r["iaaft_p"] <= P_LIMIT
        check(positive == r["positive"], "%s: stored verdict differs from p values (size %d contrast %s trial %d)" % (name, r["size"], r["contrast"], r["trial"]))
        if r["contrast"] == 0:
            check(r["truth"] == 0 and r["relative_error"] is None and r["near_truth"] is False, name + ": grainless record malformed")
            r["_joint"] = None
        else:
            check(r["truth"] > 0, name + ": non-positive truth")
            rel = abs(r["count"] - r["truth"]) / r["truth"]
            check(close(rel, r["relative_error"]), name + ": relative error differs from count and truth")
            check((rel <= NEAR) == r["near_truth"], name + ": near-truth flag differs from relative error")
            r["_joint"] = positive and rel <= NEAR
        cells.setdefault((r["size"], r["contrast"]), []).append(r)
    # per-cell summary against the stored summary csv
    summ = {(int(s["size_px"]), float(s["contrast_x_background_sd"])): s for s in csv_rows(summary_blob)}
    check(set(summ) == {(s, float(c)) for s in SIZES for c in CONTRASTS}, name + ": summary csv cells differ")
    out = {}
    for (s, c), lst in sorted(cells.items()):
        check(len(lst) == 20, "%s: cell %s/%s does not have 20 trials" % (name, s, c))
        pos = sum(1 for r in lst if r["positive"]) / 20
        row = summ[(s, float(c))]
        check(int(row["n"]) == 20 and close(pos, float(row["scramble_positive_rate"])), "%s: positive rate differs in summary csv (%s,%s)" % (name, s, c))
        if c == 0:
            check(row["count_near_truth_rate"] == "" and row["joint_rate"] == "" and row["median_count_error"] == "", name + ": grainless row should be blank")
            out[(s, c)] = dict(pos=pos)
        else:
            near = sum(1 for r in lst if r["near_truth"]) / 20
            joint = sum(1 for r in lst if r["_joint"]) / 20
            mce = statistics.median(r["relative_error"] for r in lst)
            check(close(near, float(row["count_near_truth_rate"])) and close(joint, float(row["joint_rate"]))
                  and close(mce, float(row["median_count_error"])), "%s: cell rates differ from summary csv (%s,%s)" % (name, s, c))
            out[(s, c)] = dict(pos=pos, near=near, joint=joint, mce=mce, joint_n=round(joint * 20), near_n=round(near * 20))
    nonzero = [r for r in recs if r["contrast"] > 0]
    grainless = [r for r in recs if r["contrast"] == 0]
    res = dict(joint=sum(1 for r in nonzero if r["_joint"]), nonzero=len(nonzero),
               fp=sum(1 for r in grainless if r["positive"]), grainless=len(grainless), cells=out,
               seeds={seed_of(*k) for k in keys}, keys=set(keys))
    res["ub"] = upper_bound_one_sided_95(res["fp"], res["grainless"])
    return res


def main():
    check(sys.version_info >= (3, 10), "Python 3.10+ required")
    root = os.path.dirname(os.path.abspath(__file__))
    data = load_evidence(root)
    print("[1] evidence: %d files, sizes and SHA-256 match" % len(data))

    fixed = analyse("synthetic", data["synthetic_trials.jsonl"], data["synthetic_summary.csv"])
    supp = analyse("positive_control", data["positive_control_trials.jsonl"], data["positive_control_summary.csv"])
    check(len(fixed["seeds"]) == 240 and len(supp["seeds"]) == 240, "image seeds are not distinct within a grid")
    print("[2] records: 240 + 240 = 480 synthetic trials; 12 size x contrast cells x 20 per grid; verdict, near-truth, rates and "
          "median errors all recompute and match the stored summary tables")

    for label, res, rec in (("fixed 12 px watershed, original", fixed, RECORDED["fixed"]),
                            ("supplemental threshold + distance, 12 px", supp, RECORDED["supplemental"])):
        check(res["joint"] == rec["joint"] and res["nonzero"] == rec["nonzero"], "%s: joint successes %d/%d differ from recorded" % (label, res["joint"], res["nonzero"]))
        check(res["fp"] == rec["fp"] and res["grainless"] == rec["grainless"], "%s: grainless positives differ from recorded" % label)
        check(round(res["ub"], 3) == rec["ub"], "%s: upper bound %.4f differs from recorded %.3f" % (label, res["ub"], rec["ub"]))
        best = max(c["joint"] for c in res["cells"].values() if "joint" in c)
        check(best < 0.80, "%s: a cell reached the 80%% joint rate, contradicting the recorded result" % label)
        print("    %-42s joint successes %d/%d; grainless positives %d/%d (one-sided 95%% upper bound %.1f%%); best cell joint rate %.0f%%" %
              (label, res["joint"], res["nonzero"], res["fp"], res["grainless"], 100 * res["ub"], 100 * best))
    f20 = fixed["cells"][(20, 2)]
    check(f20["near_n"] == 20 and f20["joint_n"] == 0, "fixed counter 20 px / contrast 2 differs from recorded 20/20 near truth and 0 joint")
    s20_1, s20_2 = supp["cells"][(20, 1)], supp["cells"][(20, 2)]
    check(s20_1["joint_n"] == 13 and s20_2["joint_n"] == 15, "supplemental 20 px joint counts differ from recorded 13/20 and 15/20")
    print("[3] fixed counter at 20 px, contrast 2: counts near truth 20/20 but joint successes %d/20 (the scramble test did not call them positive)" % f20["joint_n"])
    print("    supplemental counter at 20 px: joint %d/20 at contrast 1, %d/20 at contrast 2; no cell reached 80%%" % (s20_1["joint_n"], s20_2["joint_n"]))

    overlap = fixed["seeds"] & supp["seeds"]
    check(len(overlap) == RECORDED["shared_image_seeds"] and len(fixed["keys"] & supp["keys"]) == 228, "shared image-seed count differs from recorded 228")
    print("    the two grids share %d of 240 image seeds (trials 1-19 in every cell): they cannot be pooled as 480 independent fields" % len(overlap))

    # measured fields
    mf = csv_rows(data["measured_fields.csv"])
    check(len(mf) == 6, "expected 6 measured fields")
    ph = sum(1 for r in mf if float(r["phase_p"]) <= P_LIMIT and float(r["phase_q"]) <= Q_LIMIT)
    ia = sum(1 for r in mf if float(r["iaaft_p"]) <= P_LIMIT and float(r["iaaft_q"]) <= Q_LIMIT)
    both = sum(1 for r in mf if all(float(r[k]) <= lim for k, lim in
                                    (("phase_p", P_LIMIT), ("phase_q", Q_LIMIT), ("iaaft_p", P_LIMIT), ("iaaft_q", Q_LIMIT))))
    rec = RECORDED["measured"]
    check((ph, ia, both) == (rec["phase"], rec["iaaft"], rec["both"]), "field support counts %r differ from recorded" % ((ph, ia, both),))
    h2 = next(r for r in mf if r["material"] == "HZO" and r["position"] == "2")
    check((h2["spacing6"], h2["spacing12"], h2["spacing20"], h2["phase12_median"], h2["iaaft12_median"]) == ("89.0", "43.0", "14.0", "44.0", "43.0"),
          "HZO position 2 setting-sensitivity row differs from recorded")
    for r in mf:
        check(r["candidates"] == r["spacing12"].split(".")[0] and r["survived"] == "0", "candidate/survived columns inconsistent")
    print("[4] measured fields (6 held-out): both-family support %d/6 (phase-only %d/6, IAAFT-only %d/6). HZO position 2 candidate counts "
          "%s / %s / %s at 6 / 12 / 20 px; at 12 px the two surrogate medians are %s and %s." %
          (both, ph, ia, h2["spacing6"][:-2], h2["spacing12"][:-2], h2["spacing20"][:-2], h2["phase12_median"][:-2], h2["iaaft12_median"][:-2]))

    bd = csv_rows(data["boundary_survival.csv"])
    check(len(bd) == rec["boundaries"], "expected 251 candidate boundaries, got %d" % len(bd))
    surv = 0
    for r in bd:
        s = float(r["q_phase"]) <= Q_LIMIT and float(r["q_iaaft"]) <= Q_LIMIT
        check(s == (r["survives"] == "True") and r["survives"] in ("True", "False"), "stored survival flag differs from q values")
        surv += s
    check(surv == rec["survivors"], "boundary survivors %d differ from recorded 0" % surv)
    per_field = {}
    for r in bd:
        per_field[(r["material"], r["position"])] = per_field.get((r["material"], r["position"]), 0) + 1
    check(all(per_field[(r["material"], r["position"])] == int(r["candidates"]) for r in mf), "per-field boundary counts differ from candidates column")
    print("[5] candidate boundaries: %d interior watershed candidates, %d survive both per-field BY corrections at 0.05 "
          "(smallest q: phase %.3f, IAAFT %.3f)" % (len(bd), surv, min(float(r["q_phase"]) for r in bd), min(float(r["q_iaaft"]) for r in bd)))

    fz = json.loads(data["freeze.json"].decode("utf-8"))
    pz = json.loads(data["positive_control_freeze.json"].decode("utf-8"))
    check(fz["surrogates_per_family"] == SURR and pz["surrogates_per_family"] == SURR and fz["seed"] == 117400, "freeze manifests differ from recorded")
    check(pz["selected_method"] == "threshold:12" and pz["validation_trials"] == "1..20 per cell", "positive-control freeze differs from recorded")
    print("[6] freeze manifests: 40 phase + 40 IAAFT twins per field, minimum empirical p = 1/41 = %.4f; they list SHA-256 of the "
          "frozen code (code is not staged)." % (1 / 41))

    print()
    print("PASS 1.17 replay: 480 recorded synthetic trials and the 6 measured fields reproduce the saved scramble results: "
          "measured fields supported in both families 0/6; known-grain joint successes %d/180 (fixed counter) and %d/180 (supplemental); "
          "grainless positives %d/60 and %d/60; 0/251 candidate boundaries survive. No physical grain count is derived or supported." %
          (fixed["joint"], supp["joint"], fixed["fp"], supp["fp"]))
    print("SCOPE: arithmetic replay of recorded p values, verdicts and counts only. Not re-run: AFM image handling, surrogate "
          "generation, watershed counters, the BH/BY corrections, synthetic image generation. Synthetic grains are a model, not "
          "measured truth; one texture source; local power and true FDR unknown; low power of a 40-twin test. A null result is not "
          "evidence that the films lack grains. Backward/PFM checks, human labels and physical size calibration do not exist. "
          "Original acquisition folder and boundary geometry are not included.")


if __name__ == "__main__":
    try:
        main()
    except Fail as exc:
        print("FAIL 1.17 replay: " + str(exc))
        sys.exit(1)
    except Exception as exc:  # any unexpected problem is a failure, never a pass
        print("FAIL 1.17 replay: unexpected %s: %s" % (type(exc).__name__, exc))
        sys.exit(1)
