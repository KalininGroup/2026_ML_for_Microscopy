"""Self-check of the second test (confirm2) and of the conventions, from the recorded statistics. Independent code.

1. C2 lock digests; every C2 row later than the C2 lock; the C2 lock later than the last row of the main test.
2. Structure: 192 unique rows, 24 materials (4 per angle node), none used in the main test or the pilot; removed
   members are exactly the true member (`member`) or every member of the true angle (`node`).
3. Row statistics recomputed from the stored chi^2 tables (angle, margin, wrong, edge of the remaining range).
4. confirm2_summary.json counts and verdicts recomputed with separate code.
5. Conventions in both tests: chi2_best > 0 in every row (no division by zero), no exact tie between angles
   (margin > 0), fitted angle = first minimum in sorted member order.
6. Optional --compare-main FILE / --compare-c2 FILE: a rebuilt statistics file equals the shipped one in every field
   except the time stamps (`utc`, `seconds`).

Usage: python verify2.py [--compare-main other/stats.jsonl] [--compare-c2 other/confirm2_stats.jsonl]
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import cascade_hunters as ch

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--compare-main"); ap.add_argument("--compare-c2"); ap.add_argument("--out", default=str(HERE / "verify2.json"))
a = ap.parse_args()
checks = []


def check(name, ok, detail=""):
    checks.append(dict(check=name, ok=bool(ok), detail=str(detail)))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
load = lambda p: [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
lock = json.loads((HERE / "LOCK_C2.json").read_text())
for n in ("PREREG_C2.md", "confirm2.py", "mcommon.py", "LOCK.json", "stats.jsonl"):
    check(f"C2 lock digest {n}", sha(HERE / n) == lock["sha256"][n], lock["sha256"][n][:16])
main = load(HERE / "stats.jsonl"); rows = load(HERE / "confirm2_stats.jsonl")
check("C2 lock later than the main run, C2 rows later than the C2 lock",
      max(r["utc"] for r in main) < lock["utc"] < min(r["utc"] for r in rows),
      f"main last {max(r['utc'] for r in main)}, lock {lock['utc']}, C2 rows {min(r['utc'] for r in rows)} to {max(r['utc'] for r in rows)}")

idx = ch.theory_index()
names = sorted(x["name"] for x in idx)
theta = np.array([{x["name"]: x["theta"] for x in idx}[n] for n in names])
mats = sorted({r["material"] for r in rows})
check("192 unique rows, 8 per material", len(rows) == 192 and len({r["id"] for r in rows}) == 192 and all(sum(r["material"] == m for r in rows) == 8 for m in mats))
per_angle = {float(t): sum(1 for m in mats if abs(theta[names.index(m)] - t) < 1e-9) for t in sorted(set(theta))}
check("24 materials, 4 per angle node", len(mats) == 24 and set(per_angle.values()) == {4}, per_angle)
used_before = {r["exclude"] for r in main if r["exclude"]} | {"th1.04_xi10_eps6", "th1.06_xi10_eps6"}
check("no C2 material was used in the main test, the pilot or the exploratory run", not (set(mats) & used_before))
check("materials equal the locked list", mats == sorted(lock["materials"]))
bad, worst, struct = [], 0.0, True
for r in rows:
    T = np.array([[np.nan] * 4 if x is None else x for x in r["chi2"]], float)
    miss = np.isnan(T).all(1)
    i = names.index(r["material"])
    want = (np.arange(len(names)) == i) if r["mode"] == "member" else (np.abs(theta - theta[i]) < 1e-9)
    struct &= bool((miss == want).all()) and abs(r["truth"][0] - theta[i]) < 1e-12
    c = np.where(miss, np.inf, np.nanmin(np.where(miss[:, None], np.inf, T), axis=1))
    order = np.argsort(c, kind="stable"); k = int(order[0])
    j = next(int(q) for q in order[1:] if abs(theta[q] - theta[k]) > 1e-9)
    m = (c[j] - c[k]) / c[k]
    lo, hi = theta[~miss].min(), theta[~miss].max()
    edge = bool(abs(theta[k] - lo) < 1e-9 or abs(theta[k] - hi) < 1e-9)
    wrong = bool(abs(theta[k] - theta[i]) > 0.021)
    ok = abs(theta[k] - r["theta_hat"]) < 1e-12 and abs(m - r["margin"]) <= 1e-12 * max(1, abs(m)) and edge == r["edge_present"] and wrong == r["wrong"]
    worst = max(worst, abs(m - r["margin"]))
    if not ok:
        bad.append(r["id"])
    r["_m"], r["_edge"], r["_wrong"] = float(m), edge, wrong
check("removed members: the true member (member) or the whole true angle (node)", struct)
check("C2 row statistics recomputed from the tables", not bad, f"largest margin difference {worst:.2e}; mismatches {bad[:3]}")

S = json.loads((HERE / "confirm2_summary.json").read_text())
mism = []
for sname, modes in (("both", ("member", "node")), ("member", ("member",)), ("node", ("node",))):
    o = [r for r in rows if r["mode"] in modes]; X = S["sets"][sname]
    rules = {"R1_margin": lambda r: r["_m"] >= 0.10, "R2_margin_and_interior": lambda r: r["_m"] >= 0.10 and not r["_edge"],
             "interior_only": lambda r: not r["_edge"], "trust_all": lambda r: True}
    got = {rn: (sum(1 for r in o if f(r)), sum(r["_wrong"] for r in o if f(r))) for rn, f in rules.items()}
    for rn, (nt, nw) in got.items():
        if (nt, nw) != (X["rules"][rn]["trusted"], X["rules"][rn]["wrong"]):
            mism.append((sname, rn, nt, nw))
    for e in (False, True):
        for f in (False, True):
            key = f"{'edge' if e else 'interior'}|{'m<0.10' if f else 'm>=0.10'}"
            q = [r for r in o if r["_edge"] == e and (r["_m"] < 0.10) == f]
            if (len(q), sum(r["_wrong"] for r in q)) != (X["edge_x_margin"][key]["n"], X["edge_x_margin"][key]["wrong"]):
                mism.append((sname, key))
    nt, nw = got["R2_margin_and_interior"]; base = sum(r["_wrong"] for r in o) / len(o)
    if nt < 10 or sum(r["_wrong"] for r in o) < 5:
        v = "NOT ESTIMABLE"
    elif nw / nt >= base:
        v = "REFUTED"
    elif nw / nt <= 0.5 * base and X["rules"]["R2_margin_and_interior"]["risk_minus_base_ci95"][1] < 0:
        v = "SUPPORTED"
    else:
        v = "INCONCLUSIVE"
    if v != X["verdict_R2"]:
        mism.append((sname, "verdict", v, X["verdict_R2"]))
check("confirm2_summary.json counts and verdicts reproduced by separate code", not mism, mism[:4])

both = main + rows
check("chi2_best > 0 in every row of both tests (no division by zero)", all(r["chi2_best"] > 0 for r in both), f"smallest {min(r['chi2_best'] for r in both):.4g}")
check("no exact tie between angles in either test (margin > 0)", all(r["margin"] > 0 for r in both), f"smallest margin {min(r['margin'] for r in both):.3e}")
ties = 0
for r in both:
    T = np.array([[np.inf] * 4 if x is None else x for x in r["chi2"]], float).min(1)
    ties += int((T == T.min()).sum() > 1)
check("no exact tie for the best member in either test", ties == 0, ties)


def same(p, q):
    A, B = load(p), load(q)
    strip = lambda r: {k: v for k, v in r.items() if k not in ("utc", "seconds") and not k.startswith("_")}
    return len(A) == len(B) and all(strip(x) == strip(y) for x, y in zip(sorted(A, key=lambda r: r["id"]), sorted(B, key=lambda r: r["id"])))


if a.compare_main:
    check("rebuilt main statistics identical except time stamps", same(HERE / "stats.jsonl", a.compare_main), a.compare_main)
if a.compare_c2:
    check("rebuilt C2 statistics identical except time stamps", same(HERE / "confirm2_stats.jsonl", a.compare_c2), a.compare_c2)
ok = all(c["ok"] for c in checks)
Path(a.out).write_text(json.dumps(dict(all_pass=ok, n_checks=len(checks), checks=checks), indent=1))
print("ALL PASS" if ok else "FAILURES", len(checks), "checks")
sys.exit(0 if ok else 1)
