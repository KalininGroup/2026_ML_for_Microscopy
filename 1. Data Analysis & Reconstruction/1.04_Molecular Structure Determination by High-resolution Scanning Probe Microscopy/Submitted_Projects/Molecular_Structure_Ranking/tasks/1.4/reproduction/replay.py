#!/usr/bin/env python3
"""Replay of the SIMULATED 12-molecule test of task 1.4 (AFM structure ranking). Python 3.10+, stdlib only.

Run:  python3 replay.py        (no arguments; works from any directory; no network; writes nothing)

What it does
  1. Verifies SHA-256 of data/cases.csv and data/rows.csv against digests embedded below.
  2. Recounts from the saved per-candidate rows: how often the true molecule ranked first (11 of 12),
     how many of those had a credible fit (10; misfit < 0.85), the single poor fit, the one miss,
     and the controls (chance, energy alone, picture alone).
  3. Prints PASS only if every number matches; otherwise prints FAIL and exits non-zero.
No `assert` is used, so `python3 -O replay.py` checks exactly the same things.
It does NOT re-run the search or the AFM simulator. See README.md for scope and gaps."""
import sys
if sys.version_info < (3, 10):
    sys.stderr.write("FAIL: Python 3.10+ required\n"); raise SystemExit(2)
import csv, hashlib, io, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIGESTS = {  # SHA-256 of the exact bytes of each data file
    "data/cases.csv": "cf3d3da49f9ff4eb38a03ae3b000244df0e4e48f64b744b31da71d3ed4edbe87",
    "data/rows.csv": "ad078a1ecca5a7f1f4d7f7d6cf0aa90af62ea1ade50c883b53f3f2df61645435",
}
LIMIT = 0.85    # misfit threshold for a "credible" fit (as in the release checker)
EXPECT = dict(n=12, rows=504, first=11, credible=10, poor=[5], miss=[2], two=[5, 8],
              chance="1.23", energy=1, picture=10, low_pct=62, high_pct=100)

problems = []
def bad(msg):
    problems.append(msg)

def fail_now(msg):
    sys.stdout.write("FAIL: " + msg + "\n"); raise SystemExit(1)

def load(name):
    p = HERE / name
    try:
        raw = p.read_bytes()
    except OSError as e:
        fail_now(f"cannot read {name}: {e.__class__.__name__}")
    got = hashlib.sha256(raw).hexdigest()
    if got != DIGESTS[name]:
        fail_now(f"digest mismatch for {name}\n  expected {DIGESTS[name]}\n  got      {got}")
    print(f"digest ok  {name}  {got}  ({len(raw)} bytes)")
    try:
        return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))
    except (UnicodeDecodeError, csv.Error):
        fail_now(f"cannot parse {name}")

def binom_cdf(k, n, p):  # P(X <= k)
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k + 1))

def clopper_pearson(k, n, alpha=0.05):
    """exact two-sided interval, by bisection (stdlib replacement for scipy beta.ppf)"""
    def solve(f):  # f increasing in p, find root of f(p)=0 on [0,1]
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(lambda p: (1 - binom_cdf(k - 1, n, p)) - alpha / 2)   # P(X>=k) rises with p
    high = 1.0 if k == n else solve(lambda p: alpha / 2 - binom_cdf(k, n, p))             # P(X<=k) falls with p
    return low, high

def main():
    cases = load("data/cases.csv")
    rows = load("data/rows.csv")
    if len(cases) != EXPECT["n"] or [c["case"] for c in cases] != [str(i) for i in range(12)]:
        bad("case list is not 0..11")
    if len(rows) != EXPECT["rows"]:
        bad(f"expected {EXPECT['rows']} candidate rows, found {len(rows)}")

    by = {i: [] for i in range(12)}
    for r in rows:
        try:
            by[int(r["case"])].append((int(r["k"]), r["key"], float(r["s"]), float(r["e"]), float(r["j"])))
        except (KeyError, ValueError):
            fail_now("malformed candidate row")

    out = []
    for c in cases:
        i = int(c["case"]); X = by[i]
        t = next((x for x in X if x[0] == int(c["true_k"]) and x[1] == c["true_key"]), None)
        def place(col):  # 1 + number of candidates strictly better than the true one; None if never simulated
            return None if t is None else 1 + sum(x[col] < t[col] - 1e-9 for x in X)
        best = min(X, key=lambda x: x[4])  # lowest combined score j wins the ranking
        out.append(dict(i=i, formula=c["formula"], allowed=int(c["allowed"]), simulated=len(X),
                        place=place(4), picture=place(2), energy=place(3), misfit=best[2]))

    n = len(out)
    first = sum(o["place"] == 1 for o in out)
    credible = sum(o["place"] == 1 and o["misfit"] < LIMIT for o in out)
    poor = [o["i"] for o in out if o["place"] == 1 and o["misfit"] >= LIMIT]
    miss = [o["i"] for o in out if o["place"] is None]
    two = [o["i"] for o in out if o["allowed"] == 2]
    chance = sum(1 / o["allowed"] for o in out)
    energy = sum(o["energy"] == 1 for o in out)
    picture = sum(o["picture"] == 1 for o in out)
    low, high = clopper_pearson(first, n)

    print("\nSIMULATION, 12 molecules. Input: scan + molecular formula. (recount from saved rows)\n")
    print(f"{'#':>2} {'formula':<12}{'allowed':>8}{'simulated':>10}{'misfit':>8}  place of the true molecule")
    for o in out:
        tag = "never simulated (miss)" if o["place"] is None else str(o["place"])
        print(f"{o['i']:>2} {o['formula']:<12}{o['allowed']:>8}{o['simulated']:>10}{o['misfit']:>8.3f}  {tag}"
              f"{'  poor fit' if o['misfit'] >= LIMIT else ''}")
    print(f"\nTrue molecule ranked first: {first} of {n} (exact 95 % interval {100*low:.0f} to {100*high:.0f} %)")
    print(f"  with a credible fit (misfit below {LIMIT}): {credible} of {n}")
    print(f"  ranked first but poor fit: cases {poor};  never simulated (miss): cases {miss}")
    print(f"  cases with only two possible structures: {len(two)} (cases {two})")
    print(f"Controls: chance {chance:.2f}, energy alone {energy}, picture alone {picture}")

    E = EXPECT
    checks = [("first", first, E["first"]), ("credible", credible, E["credible"]), ("poor", poor, E["poor"]),
              ("miss", miss, E["miss"]), ("two-structure cases", two, E["two"]), ("chance", f"{chance:.2f}", E["chance"]),
              ("energy alone", energy, E["energy"]), ("picture alone", picture, E["picture"]),
              ("interval low %", round(100 * low), E["low_pct"]), ("interval high %", round(100 * high), E["high_pct"])]
    for name, got, want in checks:
        if got != want:
            bad(f"{name}: got {got!r}, expected {want!r}")

    if problems:
        print("\nFAIL:"); [print("  - " + p) for p in problems]
        return 1
    print("\nPASS: digests verified; recount matches 11/12 first ranks, 10/12 credible fits, 1 poor fit (case 5), 1 miss (case 2).")
    print("SCOPE: this replays the counting from saved SIMULATED scores only. It did not re-run the search, the AFM simulator or the")
    print("energies. The test scans and the fits come from the same simulator family (ppafm), so this is NOT accuracy on real")
    print("scans. n = 12; 2 cases had only two possible structures; scores are not calibrated probabilities.")
    return 0

if __name__ == "__main__":
    code = main()
    if code:
        raise SystemExit(code)
