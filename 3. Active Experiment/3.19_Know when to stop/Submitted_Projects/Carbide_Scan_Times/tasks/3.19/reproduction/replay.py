#!/usr/bin/env python3
"""Offline replay for task 3.19. Python 3.10+, standard library only, no arguments.

Verifies the SHA-256 of every shipped file, rebuilds the compact evidence tables from the
original sources and recomputes the headline numbers. Checks are plain `if ...: fail` so
they still hold under `python -O`. Writes nothing.
"""
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
MANIFEST = {
    "SOLVER_PIN.json": "3941c4e8772ab41b325b6edaeae006481fcca72eb74c388b3c125c3dce2155b0",
    "verify_solver.py": "eebb022e4d0d7b0d9dd87647ec49434b10404fee56ba4e766791eba9a64808bf",
    "sources/frane-8884e4f/tasks/3.19-frane/solutions/frane/README.md": "c6365363906bfe073bc67be7e0211accb508d7c5792694ff7ff07fbda7e7a413",
    "sources/frane-8884e4f/tasks/3.19-frane/solutions/frane/audit.py": "ac403118ced358614612a23d9df5cc4daaf7540300a36304e11cf525bf6d4ea7",
    "sources/frane-8884e4f/tasks/3.19-frane/solutions/frane/full_test/PLAN_sha1.txt": "db076a6335429faea2324463c2bf58c4cdb1607cc88601aea898ad23dbadff5f",
    "sources/frane-8884e4f/tasks/3.19-frane/solutions/frane/full_test/results/decision_trace_124.csv": "dd75845268844103d0d9b052960cf19d88081ace3633d79a949e6e9c5d02dd18",
    "sources/frane-8884e4f/tasks/3.19-frane/solutions/frane/full_test/results/failure_diagnostics.json": "0f0586009feef0c136b1bd2ad21f842379c849f54bd42f6d3c01a33e0234f791",
    "sources/frane-8884e4f/tasks/3.19-frane/solutions/frane/full_test/results/per_specimen_macro.csv": "1788dfd0acf6634e3c3ed60551960df0c001c7966ce845fc7fd34e242ebf6253",
    "sources/frane-8884e4f/tasks/3.19-frane/solutions/frane/full_test/results/summary.json": "3215ae4d2cfbfff4d9c2228c72789f3cd4bddcf02eb36395caa42ee8008354e0",
    "sources/frane-8884e4f/tasks/3.19-frane/solutions/frane/reproduce.py": "1f4f8e52a52224ead95e3c6e506d09a7ac3cd7d52f0257f011072b174d899845",
    "sources/frane-8884e4f/tasks/3.19-frane/solutions/frane/requirements.txt": "68abad939ce41277264c237af84314f4b76219d9fe90020baff6d2d34c7a7e60",
    "sources/main-4c8fc35/tasks/3.19/research/stability_1217.py": "b7c4450f2aad0f1623d917c6235d8364deff87bc0eb9cdd752412c44e47cfea0",
    "sources/main-4c8fc35/tasks/3.19/solutions/frane/out/res_gpu0.json": "1a6c4d8b1215e734d35aea486f115018e74893d034b20d8b515d3610198ea5fe",
    "sources/main-4c8fc35/tasks/3.19/solutions/frane/out/res_gpu1.json": "45040adcf9138aacda8a3f8054c62ae6738bb9438381c9e71376f5d609c015fc",
    "sources/main-4c8fc35/tasks/3.19/solutions/frane/selection.csv": "b83c03f219573addbf3d71b9059f825336e24e368fab17e091336c9f0f3ab04f",
    "evidence/policies_124.csv": "29bb6307779a226a808f2b4b839dea8608bf145052130b3778dd9ad5145eb90b",
    "evidence/rule_by_specimen.csv": "6d8c328c424dd4bcaed8f7d6907465a70811fd1b9705140d506b8c4934140519",
    "evidence/stability_12_regions.csv": "1dd1ac0879d473bce49b2c20e2902fe437ee5a0be2cb049bd25532bd9b9f0126"
}


def fail(reason):
    print("FAIL " + reason, file=sys.stderr)
    raise SystemExit(1)


def require(condition, reason):
    if not condition:
        fail(reason)


def check_files():
    """Every file under sources/ and evidence/ must be listed with its digest, and nothing else."""
    found = {}
    for name in ("SOLVER_PIN.json", "verify_solver.py"):
        if (HERE / name).is_file():
            found[name] = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
    for sub in ("sources", "evidence"):
        base = HERE / sub
        require(base.is_dir(), "missing folder " + sub)
        for p in sorted(base.rglob("*")):
            require(not p.is_symlink(), "symbolic link " + p.name)
            if p.is_file():
                found[p.relative_to(HERE).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    allowed = {"README.md", "replay.py", "sources", "evidence", "SOLVER_PIN.json", "verify_solver.py"}
    stray = sorted(p.name for p in HERE.iterdir() if p.name not in allowed)
    require(not stray, "unlisted entry " + ", ".join(stray))
    for name, digest in MANIFEST.items():
        require(name in found, "missing file " + name)
        require(found[name] == digest, "digest mismatch " + name)
    extra = sorted(set(found) - set(MANIFEST))
    require(not extra, "unlisted file " + ", ".join(extra))
    return len(MANIFEST)


def read(name):
    return (HERE / name).read_bytes()


def table(rows, fields):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(fields)
    for r in rows:
        w.writerow([r[f] for f in fields])
    return out.getvalue().encode()


from statistics import variance

F = "sources/frane-8884e4f/tasks/3.19-frane/solutions/frane/"
M = "sources/main-4c8fc35/tasks/3.19/solutions/frane/"
TRACE = F + "full_test/results/decision_trace_124.csv"
SUMMARY = F + "full_test/results/summary.json"
TOL = 5.0  # wrong = accepted answer more than 5 pp from the reference


def rows_trace():
    return list(csv.DictReader(io.StringIO(read(TRACE).decode())))


def pack(n, err, acc, cost):
    a = [i for i in range(n) if acc[i]]
    return dict(n=n, answered=len(a), mean_error_pp=round(mean(err[i] for i in a), 2),
                wrong=sum(err[i] > TOL for i in a), mean_cost_M_us=round(mean(cost), 2))


def policies(T):
    f = lambda k: [float(r[k]) for r in T]
    q, s, c0, c1 = f("quick_error_pp"), f("slow_error_pp"), f("quick_cost_M_us"), f("slow_extra_cost_M_us")
    rs = [r["rule_action"] == "slow" for r in T]
    ra = [r["rule_accepted"] == "1" for r in T]
    k5 = [r["slow_at_5kV_posthoc_takes_slow"] == "1" for r in T]
    tm = f("training_mean_error_pp")
    n, yes, none = len(T), [True] * len(T), [0.0] * len(T)
    P = {
        "training_mean_no_image": pack(n, tm, yes, none),
        "always_quick": pack(n, q, yes, c0),
        "always_slow": pack(n, s, yes, [a + b for a, b in zip(c0, c1)]),
        "slow_at_5kV_POST_HOC": pack(n, [s[i] if k5[i] else q[i] for i in range(n)], yes,
                                      [c0[i] + (c1[i] if k5[i] else 0) for i in range(n)]),
        "rule": pack(n, [s[i] if rs[i] else q[i] for i in range(n)], ra,
                     [c0[i] + (c1[i] if rs[i] else 0) for i in range(n)]),
    }
    nl = sum(ra[i] and not rs[i] for i in range(n))
    nh = sum(ra[i] and rs[i] for i in range(n))
    pq, ps = sum(x > TOL for x in q) / n, sum(x > TOL for x in s) / n
    P["random_same_counts_expectation"] = dict(
        n=n, answered=nl + nh,
        mean_error_pp=round((nl * mean(q) + nh * mean(s)) / (nl + nh), 2),
        wrong=round(nl * pq + nh * ps, 1), mean_cost_M_us=round(mean(c0) + sum(rs) / n * mean(c1), 2))
    return P, rs, ra


def stability():
    """Retrospective single low-BSE-image comparison on the 12 known regions (main research/stability_1217.py, no fitting)."""
    raw = []
    for i in range(2):
        raw.extend(json.loads(read(M + "out/res_gpu%d.json" % i).decode()))
    costs = {r["roi"]: float(r["dwell_s"]) * 1024 ** 2 for r in csv.DictReader(io.StringIO(read(M + "selection.csv").decode()))
             if r["view"] == "bse_low"}
    specimens = sorted({r["specimen"] for r in raw})
    require(len(specimens) == 3, "specimens")

    def fold(train, held):
        regions = sorted({r["roi"] for r in raw if r["specimen"] == held})
        require(len(regions) == 4, "regions")
        for roi in regions:
            g = [r for r in raw if r["specimen"] == held and r["roi"] == roi and r["view"] == "bse_low" and set(r["train"]) == set(train)]
            require(len(g) == len({(r["arch"], r["seed"]) for r in g}) == 4, "four networks")
            require(len({r["true"] for r in g}) == 1, "one truth")
            yield roi, [(r["hard"], r["hard_scales"]) for r in g], g[0]["true"]

    def predict(controls, rows):
        floor = mean(variance(sc) for case in controls for _, sc in case) + 1e-10
        w = [1 / (floor + variance(sc)) for _, sc in rows]
        return sum(v * x for (v, _), x in zip(rows, w)) / sum(w)

    cases = []
    for held in specimens:
        a, b = [x for x in specimens if x != held]
        controls = [x for _, x, _ in [*fold([a], b), *fold([b], a)]]
        for roi, rows, truth in fold([a, b], held):
            cases.append(dict(held_out=held, region=roi, cost_M_us=round(costs[roi] / 1e6, 4),
                              mean_error_pp=round(abs(mean(v for v, _ in rows) - truth) * 100, 4),
                              stability_error_pp=round(abs(predict(controls, rows) - truth) * 100, 4)))
    require(len(cases) == 12, "twelve regions")
    return cases


def derive():
    T = rows_trace()
    require(len(T) == 124, "124 pairs")
    P, rs, ra = policies(T)
    spec = []
    for sp in sorted({r["specimen"] for r in T}):
        idx = [i for i, r in enumerate(T) if r["specimen"] == sp]
        acc = [i for i in idx if ra[i]]
        err = {i: float(T[i]["slow_error_pp" if rs[i] else "quick_error_pp"]) for i in idx}
        spec.append(dict(specimen=sp, pairs=len(idx), answered=len(acc), mean_error_pp=round(mean(err[i] for i in acc), 2),
                         wrong=sum(err[i] > TOL for i in acc)))
    pol = [dict(policy=k, **{f: v[f] for f in ("answered", "mean_error_pp", "wrong", "mean_cost_M_us")}) for k, v in P.items()]
    return {"evidence/policies_124.csv": table(pol, ["policy", "answered", "mean_error_pp", "wrong", "mean_cost_M_us"]),
            "evidence/rule_by_specimen.csv": table(spec, ["specimen", "pairs", "answered", "mean_error_pp", "wrong"]),
            "evidence/stability_12_regions.csv": table(stability(), ["held_out", "region", "cost_M_us", "mean_error_pp", "stability_error_pp"])}


def load(name):
    return list(csv.DictReader(io.StringIO(read(name).decode())))


def main():
    nfiles = check_files()
    for name, data in derive().items():
        require(read(name) == data, "evidence does not match sources: " + name)
    T = rows_trace()
    P, rs, ra = policies(T)
    out = {"policies_124_unused_pairs": P}
    R = P["rule"]
    require((R["answered"], R["wrong"], R["mean_error_pp"], R["mean_cost_M_us"]) == (93, 17, 3.32, 5.11), "rule headline %r" % R)
    require(P["always_quick"]["wrong"] == 37 and P["always_quick"]["mean_error_pp"] == 5.12, "always quick")
    require(P["always_slow"]["wrong"] == 21 and P["always_slow"]["mean_error_pp"] == 2.83 and P["always_slow"]["mean_cost_M_us"] == 12.26, "always slow")
    require(P["slow_at_5kV_POST_HOC"]["wrong"] == 24 and P["slow_at_5kV_POST_HOC"]["mean_error_pp"] == 3.18 and P["slow_at_5kV_POST_HOC"]["mean_cost_M_us"] == 4.9, "5 kV")
    require(P["training_mean_no_image"]["wrong"] == 124 and P["training_mean_no_image"]["mean_error_pp"] == 14.17, "training mean")
    rnd = P["random_same_counts_expectation"]
    require((rnd["mean_error_pp"], rnd["wrong"], rnd["mean_cost_M_us"]) == (4.78, 25.9, 4.96), "random %r" % rnd)
    out["rule_wrong_of_accepted"] = "17/93 (%.1f%%)" % (100 * 17 / 93)
    out["rule_wrong_of_all_124"] = "17/124 (%.1f%%)" % (100 * 17 / 124)

    # cross-check against the frozen summary written by the original run (row C is never read)
    prim = json.loads(read(SUMMARY).decode())["primary"]["rule"]
    pt = prim["point"]
    require(round(pt["mae"], 2) == R["mean_error_pp"] and int(pt["wrong"]) == 17 and round(pt["cost"], 2) == R["mean_cost_M_us"]
            and round(pt["cov"] * 124) == 93, "trace and frozen summary disagree")
    out["recorded_not_recomputed"] = dict(wrong_share_CI95=[round(x, 3) for x in prim["ci"]["wshare"]],
                                          region_exchange_p=round(prim["exchange_p"], 3),
                                          note="from summary.json; 12 regions only, sensitive to specimen grouping; no significance claim")

    # decisions
    eff = {}
    for r in T:
        eff[r["upgrade_effect"]] = eff.get(r["upgrade_effect"], 0) + 1
    ref = {}
    for r in T:
        if r["refusal_verdict"]:
            ref[r["refusal_verdict"]] = ref.get(r["refusal_verdict"], 0) + 1
    require(sum(rs) == 45 and sum(1 for a in ra if not a) == 31 and eff.get("helped") == 20 and eff.get("wasted") == 21
            and eff.get("hurt") == 4 and ref == {"refusal_unneeded": 18, "refusal_needed": 13}, "decision counts")
    out["decisions"] = dict(upgraded_to_slow=45, refused=31, helped=20, wasted=21, hurt=4, refusals_unneeded=18, refusals_needed=13)

    # per specimen, equal weight per specimen
    spec = load("evidence/rule_by_specimen.csv")
    got = {r["specimen"]: (int(r["answered"]), int(r["pairs"]), int(r["wrong"])) for r in spec}
    require(got == {"AsCast": (12, 42, 4), "Q980_0h_WC": (42, 42, 6), "Q980_9h_AC": (39, 40, 7)}, "per-specimen %r" % got)
    out["rule_by_specimen_answered_pairs_wrong"] = got

    # failure modes
    wrong5 = sum(1 for i, r in enumerate(T) if ra[i] and float(r["slow_error_pp" if rs[i] else "quick_error_pp"]) > TOL and r["kv"] == "5")
    acc5 = sum(1 for i, r in enumerate(T) if ra[i] and r["kv"] == "5")
    require((wrong5, acc5) == (12, 33), "5 kV failures %r" % ((wrong5, acc5),))
    out["failures"] = dict(wrong_accepts_at_5kV="12 of 17 (12 of 33 accepted there)",
                           safety="17 of 93 accepted answers more than 5 pp off")

    # separate block: retrospective single-image comparison on the 12 known regions
    st = load("evidence/stability_12_regions.csv")
    old = round(mean(float(r["mean_error_pp"]) for r in st), 3)
    new = round(mean(float(r["stability_error_pp"]) for r in st), 3)
    wo, wn = sum(float(r["mean_error_pp"]) > TOL for r in st), sum(float(r["stability_error_pp"]) > TOL for r in st)
    known = json.loads(read(SUMMARY).decode())["known"]["low"]["point"]
    require((old, new, wo, wn) == (2.397, 2.168, 1, 0) and abs(old - known["mae"]) < 1e-3, "retrospective block")
    biggest = round(max(float(r["stability_error_pp"]) for r in st), 3)
    reversal = [r["region"] for r in st
                if mean(float(x["stability_error_pp"]) for x in st if x is not r) >= mean(float(x["mean_error_pp"]) for x in st if x is not r)]
    require(biggest == 4.933 and reversal == ["AsCast_Detail_Nital"], "deletion check %r %r" % (biggest, reversal))
    out["separate_retrospective_12_known_regions"] = dict(
        largest_weighted_error_pp=biggest, removing_this_region_reverses_the_mean_advantage=reversal,
        mean_of_four_networks_MAE_pp=old, wrong_over_5pp=wo, stability_weighted_MAE_pp=new, wrong_over_5pp_stability=wn,
        status="retrospective replay of saved predictions, single low BSE image, no pre-registration; the 3.19 rule form and 5 pp threshold were chosen after seeing these 12 errors; never pooled with 17/93")
    out["excluded"] = "Row C (fixed-alarm familiarity): its threshold used errors on the held-out steel; not read or reported here."

    print(json.dumps(out, indent=1, ensure_ascii=False))
    print("PASS task 3.19: %d shipped files verified, 124 pairs and 12 regions recomputed." % nfiles)
    print("  Rule: 93/124 answered, 17/93 wrong (18.3%), 3.32 pp, 5.11 M us; always quick 5.12 pp (37 wrong); always slow 2.83 pp (21 wrong, 12.26 M us)")
    print("  Baselines: training mean 14.17 pp (124/124 wrong); random with the same counts 4.78 pp, 25.9 wrong of 93, 4.96 M us; post hoc slow-at-5-kV 3.18 pp, 24/124")
    print("  SAFETY FAILED: 17 of 93 accepted answers are more than 5 pp off; 12 of them at 5 kV. Row C excluded.")
    print("  Separate: retrospective starter-panel check, 12 known regions, 2.397 vs 2.168 pp (1 vs 0 wrong); largest weighted error 4.933 pp; dropping AsCast_Detail_Nital reverses the advantage; not pooled.")
    print("  SCOPE: saved predictions of the same 12 regions of one alloy (3 specimens); no new specimens, no training, no blind data.")


if __name__ == "__main__":
    main()
