#!/usr/bin/env python3
"""Replay of the recorded task 1.23 result (hybrid optical-flow/DIC on 60 simulated image pairs).

What this does (standard library only, Python 3.10+, no arguments, independent of the
current directory):

  1. verifies size and SHA-256 of every file in evidence/ against digests embedded here,
     and refuses unexpected extra files or links;
  2. parses the recorded per-pair numeric rows (60 simulated pairs, no images) from the
     very bytes that were hashed;
  3. recomputes the headline values (median paired speed ratio, displacement and strain
     RMSE ratios, flow-alone ratio, DIC/flow shares, accepted-flow breaches, per-type
     medians, before/after-interruption timing, pure-shift DIC bias) and compares them
     with the recorded values;
  4. lists the rejected cases and failed preset limits;
  5. prints PASS plus the scope of what was and was not reproduced, else FAIL and exit 1.

It does NOT re-run image generation, optical flow or DIC. Checks use explicit tests, never
`assert`, so they still run under `python -O`.
"""
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import statistics
import sys

TASK = "1.23"

# --- digests of the staged evidence (trust anchor lives in this file) -------------------
EVIDENCE = {
    "simulation_pairs.csv": (19552, "b046661b380a2c1d85b1299a597588dd0437d73217c7b0bc6c9740d72cc63f62"),
    "simulation_intervals.csv": (1605, "a772a1674212a9543da3df75af5d6a10c37490bf6712894884910267fe93a48d"),
    "limits.csv": (110, "d87dab0b3a3c15d8123676dfdc8ae399db522ffe5060f312e97bd1da900e0223"),
    "development.csv": (274, "c8fd307cff6b39febcfa04415aa2c57c3b9556dd82fa66150eb06078de873453"),
    "headline_check.txt": (585, "9534804e12df6a1b4ff13d06f654d72cd036d50c1eb73edd33dca179a8b84f19"),
    "outside3.json": (446, "9bc362e4a2d9887f6efb7ca304a09a9e74d099f58d40b0dbdea0585dbbce5a71"),
    "interruption_timing.json": (1329, "0a8490d0378b08216c0870d4ea3c4ececd3584f9b181d5431605a5a496dbd070"),
    "baseline3.json": (5368, "fb401fd402dbc3e80691e4f8dd66cddc3aaadcff36fe4dcd4074ea095a9035f2"),
}

# --- recorded headline values (from the saved run, 2026-12-17 14:08:54 CET) -------------
RECORDED = {
    "speed": 2.3923303584813755,
    "disp_ratio": 0.7923593095694662,
    "strain_ratio": 0.9412358651430355,
    "flow_only_disp_ratio": 0.6423027469861469,
    "time_dic": 0.39492285437881947,
    "time_hybrid": 0.15127889602445066,
    "dic_px": 0.07963228875613668,
    "hybrid_px": 0.06313028706038165,
    "keep": 0.10223143927315992,
    "fallback": 0.30483731528359703,
    "unreliable": 0.593240050104188,
    "max_pure_shift_bias_px": 0.009058250044140678,
}
RECORDED_INTERVALS = {  # numpy pair-bootstrap intervals, recorded (not re-derived exactly)
    "speed": (1.9974057615298684, 3.06528923027206),
    "disp_ratio": (0.6865630336235531, 0.8617901854250694),
    "strain_ratio": (0.8579377699684511, 1.0667016886082163),
}
KINDS = ("rigid", "bend", "crack", "slipband", "patchloss", "photometric")
RECORDED_BY_KIND = {
    "rigid": 0.8597192716834314, "bend": 0.7923593095694662, "crack": 0.8793268334904234,
    "slipband": 0.7430393559913433, "patchloss": 0.5827551694499005,
    "photometric": 0.6359852329074096,
}
EXACT_TOL = 1e-9
BOOT_REPS = 20000
BOOT_REL_TOL = 0.06  # stdlib bootstrap vs recorded numpy bootstrap (different RNG)


class Fail(Exception):
    pass


def check(cond, msg):
    """Explicit check (not `assert`): survives python -O."""
    if not cond:
        raise Fail(msg)


def close(a, b, tol=EXACT_TOL):
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(b))


def load_evidence(root):
    ev = os.path.join(root, "evidence")
    check(os.path.isdir(ev) and not os.path.islink(ev), "evidence/ directory missing or a link")
    present = sorted(os.listdir(ev))
    check(present == sorted(EVIDENCE), "evidence/ file set differs from manifest: %r" % (present,))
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


def rows_from_csv(blob):
    return list(csv.DictReader(io.StringIO(blob.decode("utf-8"), newline="")))


def boot_median_ci(values, rng):
    n = len(values)
    meds = []
    for _ in range(BOOT_REPS):
        meds.append(statistics.median([values[rng.randrange(n)] for _ in range(n)]))
    meds.sort()
    return meds[int(0.025 * BOOT_REPS)], meds[int(0.975 * BOOT_REPS) - 1]


def main():
    check(sys.version_info >= (3, 10), "Python 3.10+ required")
    root = os.path.dirname(os.path.abspath(__file__))
    data = load_evidence(root)
    print("[1] evidence: %d files, sizes and SHA-256 match" % len(data))

    # ---- parse the 60 pair rows ------------------------------------------------------
    rows = rows_from_csv(data["simulation_pairs.csv"])
    check(len(rows) == 60, "expected 60 pairs, got %d" % len(rows))
    num = ["seed", "dic_s", "hybrid_s", "speed_ratio", "dic_px", "hybrid_px", "flow_px",
           "dic_microstrain", "hybrid_microstrain", "disp_ratio", "strain_ratio", "keep",
           "fallback", "unreliable", "fallback_failed", "accepted_n",
           "accepted_bad_fraction", "dic_spread", "hybrid_spread", "load1"]
    P = []
    for r in rows:
        p = {k: float(r[k]) for k in num}
        p["kind"] = r["kind"]
        for k in num:
            check(math.isfinite(p[k]), "non-finite value in column " + k)
        check(p["kind"] in KINDS, "unknown field type " + p["kind"])
        for k in ("dic_s", "hybrid_s", "dic_px", "hybrid_px", "flow_px", "dic_microstrain", "hybrid_microstrain"):
            check(p[k] > 0, "non-positive " + k)
        P.append(p)
    seeds = sorted(int(p["seed"]) for p in P)
    check(seeds == list(range(12000, 12060)), "seeds are not the 60 distinct values 12000-12059")
    for k in KINDS:
        check(sum(1 for p in P if p["kind"] == k) == 10, "field type %s does not have 10 pairs" % k)
    print("[2] rows: 60 pairs, distinct seeds 12000-12059, 6 types x 10, all values finite")

    # ---- recompute per-pair ratios from raw columns, cross-check stored ratios --------
    for p in P:
        p["speed"] = p["dic_s"] / p["hybrid_s"]
        p["disp"] = p["hybrid_px"] / p["dic_px"]
        p["strain"] = p["hybrid_microstrain"] / p["dic_microstrain"]
        p["flow"] = p["flow_px"] / p["dic_px"]
        check(close(p["speed"], p["speed_ratio"]) and close(p["disp"], p["disp_ratio"])
              and close(p["strain"], p["strain_ratio"]), "stored ratio disagrees with raw columns, seed %d" % p["seed"])
    med = statistics.median
    got = {
        "speed": med(p["speed"] for p in P),
        "disp_ratio": med(p["disp"] for p in P),
        "strain_ratio": med(p["strain"] for p in P),
        "flow_only_disp_ratio": med(p["flow"] for p in P),
        "time_dic": med(p["dic_s"] for p in P),
        "time_hybrid": med(p["hybrid_s"] for p in P),
        "dic_px": med(p["dic_px"] for p in P),
        "hybrid_px": med(p["hybrid_px"] for p in P),
        "keep": statistics.fmean(p["keep"] for p in P),
        "fallback": statistics.fmean(p["fallback"] for p in P),
        "unreliable": statistics.fmean(p["unreliable"] for p in P),
    }

    # recorded headline text must agree with the constants above (two independent records)
    text = data["headline_check.txt"].decode("utf-8")
    m = re.search(r"speed \[([^,\]]+), ([^,\]]+), ([^,\]]+)\] displacement ratio \[([^,\]]+), ([^,\]]+), ([^,\]]+)\]"
                  r" strain ratio \[([^,\]]+), ([^,\]]+), ([^,\]]+)\]", text)
    check(m is not None and text.startswith("pairs 60 "), "headline_check.txt not in expected form")
    f = [float(x) for x in m.groups()]
    check(close(f[0], RECORDED["speed"]) and close(f[3], RECORDED["disp_ratio"]) and close(f[6], RECORDED["strain_ratio"]),
          "headline_check.txt disagrees with embedded recorded values")
    check((f[1], f[2]) == RECORDED_INTERVALS["speed"] and (f[4], f[5]) == RECORDED_INTERVALS["disp_ratio"]
          and (f[7], f[8]) == RECORDED_INTERVALS["strain_ratio"], "recorded intervals disagree with headline_check.txt")

    for k, v in got.items():
        check(close(v, RECORDED[k]), "%s recomputed %.12g != recorded %.12g" % (k, v, RECORDED[k]))
    inter = {r["measure"]: r for r in rows_from_csv(data["simulation_intervals.csv"])}
    for k, key in (("speed", "speed"), ("disp_ratio", "disp_ratio"), ("strain_ratio", "strain_ratio"),
                   ("flow_only_disp_ratio", "flow_only_disp_ratio")):
        check(close(got[k], float(inter[key]["estimate"])), k + " disagrees with simulation_intervals.csv")
    print("[3] recomputed from the 60 rows (recorded value in brackets, all agree to 1e-9):")
    print("    DIC time / hybrid time, median of paired ratios : %.4fx  [%.4fx]" % (got["speed"], RECORDED["speed"]))
    print("    median time DIC / hybrid                        : %.3f s / %.3f s" % (got["time_dic"], got["time_hybrid"]))
    print("    hybrid / DIC displacement RMSE ratio            : %.4f  [%.4f]" % (got["disp_ratio"], RECORDED["disp_ratio"]))
    print("    median displacement RMSE hybrid vs DIC          : %.4f vs %.4f px" % (got["hybrid_px"], got["dic_px"]))
    print("    hybrid / DIC strain RMSE ratio                  : %.4f  [%.4f]" % (got["strain_ratio"], RECORDED["strain_ratio"]))
    print("    flow-alone / DIC displacement RMSE ratio        : %.4f  [%.4f]" % (got["flow_only_disp_ratio"], RECORDED["flow_only_disp_ratio"]))
    print("    mean shares kept flow / DIC fallback / unreliable: %.1f%% / %.1f%% / %.1f%%" %
          (100 * got["keep"], 100 * got["fallback"], 100 * got["unreliable"]))

    # ---- per-type displacement medians --------------------------------------------------
    by_kind = {k: med(p["disp"] for p in P if p["kind"] == k) for k in KINDS}
    for k in KINDS:
        check(close(by_kind[k], RECORDED_BY_KIND[k]), "per-type median differs for " + k)
        check(close(by_kind[k], float(inter[k + "_disp_ratio"]["estimate"])), "per-type estimate differs in intervals csv: " + k)
    worst = max(by_kind, key=by_kind.get)
    print("[4] per-type median displacement ratio: " + ", ".join("%s %.3f" % (k, by_kind[k]) for k in KINDS))
    print("    worst type: %s %.3f (preset limit: none above 2)" % (worst, by_kind[worst]))

    # ---- stdlib bootstrap over pairs (consistency, not bit-identical to numpy) ---------
    rng = random.Random(1223)
    print("[5] independent stdlib pair-bootstrap, %d resamples (saved numpy intervals in brackets):" % BOOT_REPS)
    for label, key in (("speed", "speed"), ("disp_ratio", "disp"), ("strain_ratio", "strain")):
        lo, hi = boot_median_ci([p[key] for p in P], rng)
        rlo, rhi = RECORDED_INTERVALS[label]
        check(abs(lo - rlo) <= BOOT_REL_TOL * rlo and abs(hi - rhi) <= BOOT_REL_TOL * rhi,
              "%s bootstrap interval [%.3f, %.3f] too far from recorded [%.3f, %.3f]" % (label, lo, hi, rlo, rhi))
        print("    %-12s [%.3f, %.3f]   [%.3f, %.3f]" % (label, lo, hi, rlo, rhi))

    # ---- rejected cases ------------------------------------------------------------------
    breach = [p for p in P if p["accepted_bad_fraction"] > 0.10]
    empty = [p for p in P if int(p["accepted_n"]) == 0]
    spread = [p for p in P if p["dic_spread"] > 0.15 or p["hybrid_spread"] > 0.15]
    check(len(breach) == 3 and len(empty) == 28 and len(spread) == 9, "rejected-case counts differ from recorded 3 / 28 / 9")
    check(close(len(breach) / 60, 0.05), "breach fraction differs from recorded 5%")
    check(len({int(p["seed"]) for p in breach}) == 3, "duplicate breach seeds")
    print("[6] rejected / failed cases:")
    print("    pairs whose accepted flow breached the allowance (>10%% of accepted vectors above 0.10 px): %d/60 = %.0f%%  seeds %s"
          % (len(breach), 100 * len(breach) / 60, ", ".join("%s %d" % (p["kind"], p["seed"]) for p in breach)))
    print("    pairs where the accepted set was empty (zero points accepted, counted as no breach): %d/60" % len(empty))
    print("      by type: " + ", ".join("%s %d" % (k, sum(1 for p in empty if p["kind"] == k)) for k in KINDS))
    print("    pairs with >15%% timing spread after retries: %d/60" % len(spread))

    limits = {r["final3_limit"]: r["passed"] == "True" for r in rows_from_csv(data["limits.csv"])}
    verdict = {
        "speed": got["speed"] >= 3.0 and RECORDED_INTERVALS["speed"][0] >= 2.0,
        "displacement": got["disp_ratio"] <= 1.35 and RECORDED_INTERVALS["disp_ratio"][1] <= 1.60,
        "strain": got["strain_ratio"] <= 1.50,
        "types": max(by_kind.values()) <= 2.0,
        "calibration": len(breach) / 60 <= 0.10,
        "shares": got["fallback"] <= 0.20 and got["unreliable"] <= 0.15,
    }
    for k, v in verdict.items():
        check(limits.get(k) is v, "limit %s: recomputed %s != recorded %s" % (k, v, limits.get(k)))
    check(set(limits) == set(verdict), "limits.csv key set unexpected")
    print("    preset limits recomputed vs limits.csv: " + ", ".join("%s %s" % (k, "pass" if v else "FAIL") for k, v in verdict.items()))
    print("    => speed (>=3x) and shares (DIC<=20%, unreliable<=15%) FAIL; the rest pass (see scope below).")
    check(not verdict["speed"] and not verdict["shares"], "expected the two recorded failures")

    # ---- interruption split --------------------------------------------------------------
    timing = json.loads(data["interruption_timing.json"].decode("utf-8"))
    P_sorted = sorted(P, key=lambda p: p["seed"])
    before, after = P_sorted[:24], P_sorted[24:]
    sb, sa = med(p["speed"] for p in before), med(p["speed"] for p in after)
    check(close(sb, timing["before"]["speed"][0]) and close(sa, timing["after"]["speed"][0]), "before/after speeds differ from recorded")
    check(close(med(p["load1"] for p in before), timing["before"]["median_load1"]) and
          close(med(p["load1"] for p in after), timing["after"]["median_load1"]), "median loads differ from recorded")
    stable = [p for p in P if p["dic_spread"] <= 0.15 and p["hybrid_spread"] <= 0.15]
    check(len(stable) == timing["stable_sensitivity"]["n"] == 51, "stable-pair count differs from recorded 51")
    ss = med(p["speed"] for p in stable)
    check(close(ss, timing["stable_sensitivity"]["speed"][0]), "stable-subset speed differs from recorded")
    print("[7] timing: median speed before/after interruption (24/36 pairs, median load %.1f/%.1f): %.2fx / %.2fx; "
          "51 stable pairs: %.2fx" % (med(p["load1"] for p in before), med(p["load1"] for p in after), sb, sa, ss))
    print("    these groups have different field compositions; no matched speed claim for flow alone.")

    # ---- pure-shift DIC bias (separate development check) ---------------------------------
    base = json.loads(data["baseline3.json"].decode("utf-8"))
    mb = max(max(abs(r["bias_u"]), abs(r["bias_v"])) for r in base["rows"])
    check(len(base["rows"]) == 11 and close(mb, RECORDED["max_pure_shift_bias_px"]) and close(mb, base["max_abs_bias"]),
          "pure-shift max bias differs from recorded")
    check(mb <= 0.02, "pure-shift bias above preset limit 0.02 px")
    lo, hi = base["pair_bootstrap_ci"][1], base["pair_bootstrap_ci"][2]
    print("[8] separate pure-shift DIC axis bias (11 shifts x 3 crops, recorded rows): max |bias| = %.5f px "
          "(recorded interval [%.5f, %.5f]; limit 0.02)" % (mb, lo, hi))

    # ---- recorded-only items --------------------------------------------------------------
    dev = {r["name"]: r for r in rows_from_csv(data["development.csv"])}
    out = json.loads(data["outside3.json"].decode("utf-8"))
    check(close(float(dev["TIFF"]["speed"]), 1.5723529541136316) and close(float(dev["BMP"]["unreliable"]), 0.9998043265572345),
          "development.csv differs from recorded values")
    check(out["truth_u"] == 0.3 and close(out["ours_vector_median_error"], 0.008192221899058699)
          and close(out["dic_vector_median_error"], 0.003069521274091583), "outside3.json differs from recorded values")
    print("[9] recorded only (digest-verified, NOT recomputable here): real-frame development TIFF speed %.2fx with %.1f%% DIC "
          "fallback, BMP %.2f%% flagged unreliable, no displacement or strain truth; single simulated 0.3 px outside check "
          "median vector error %.4f (hybrid) vs %.4f px (DIC)." %
          (float(dev["TIFF"]["speed"]), 100 * float(dev["TIFF"]["fallback"]), 100 * float(dev["BMP"]["unreliable"]),
           out["ours_vector_median_error"], out["dic_vector_median_error"]))

    print()
    print("PASS 1.23 replay: 60 recorded simulated pairs reproduce the saved headline: "
          "DIC/hybrid time %.3fx, hybrid/DIC displacement RMSE ratio %.3f, strain ratio %.3f; "
          "speed target (>=3x) and DIC-share/unreliable-share targets are REJECTED as recorded." %
          (got["speed"], got["disp_ratio"], got["strain_ratio"]))
    print("SCOPE: arithmetic replay of recorded per-pair numbers only. Not re-run: image synthesis, optical flow, DIC, "
          "timing, model training. Timings are machine- and load-dependent and cannot be reproduced from this folder. "
          "Intervals in [5] are an independent stdlib bootstrap, not bit-identical to the saved numpy ones. "
          "Simulation only; no real-specimen accuracy or strain claim. Original frames are not included.")


if __name__ == "__main__":
    try:
        main()
    except Fail as exc:
        print("FAIL 1.23 replay: " + str(exc))
        sys.exit(1)
    except Exception as exc:  # any unexpected problem is a failure, never a pass
        print("FAIL 1.23 replay: unexpected %s: %s" % (type(exc).__name__, exc))
        sys.exit(1)
