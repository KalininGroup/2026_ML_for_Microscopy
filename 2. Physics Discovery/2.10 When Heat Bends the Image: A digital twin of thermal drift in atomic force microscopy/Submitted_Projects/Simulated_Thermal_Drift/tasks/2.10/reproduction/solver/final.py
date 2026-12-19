"""Frozen final test. Seed = hash of the frozen files, so the test worlds did not exist before the freeze. Runs once."""
import csv, hashlib, json, os, sys
import numpy as np
FILES = ["PLAN.md", "twin.py", "worlds.py", "estimators.py", "evaluate.py", "final.py"]
KEYS = ["X", "Y", "Z", "D3", "scan"]
MAIN, LIVE, AFTER, BEFORE = "bank V3", "fused bank V3 live", "fused bank V3 after", "tracked before + bank V3"


def digest():
    h = hashlib.sha256()
    for f in FILES: h.update(open(f, "rb").read())
    return h.hexdigest()


def load(path="results/final_cases.csv"):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in KEYS: r[k] = float(r[k])
        r["world"], r["extra"], r["prog"] = int(r["world"]), int(r["extra"]), int(r["prog"])
    return rows


def paired(rows, a, b, mode, phase, key="D3", extra=None, B=20000):
    """a minus b (negative = a better): mean over worlds, 95% world bootstrap, cases better / worse."""
    g = lambda arm: {(r["world"], r["prog"]): r[key] for r in rows if r["arm"] == arm and r["mode"] == mode
                     and r["phase"] == phase and (extra is None or r["extra"] == extra)}
    A, C = g(a), g(b); ks = sorted(A); d = np.array([A[k] - C[k] for k in ks]); w = np.array([k[0] for k in ks])
    m = np.array([d[w == u].mean() for u in np.unique(w)])
    bs = m[np.random.default_rng(0).integers(0, len(m), (B, len(m)))].mean(1)
    return dict(mean=float(m.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)),
                better=int((d < 0).sum()), worse=int((d > 0).sum()), n=len(d))


def level(rows, arm, mode, phase, key="D3"):
    v = {}
    for r in rows:
        if r["arm"] == arm and r["mode"] == mode and r["phase"] == phase: v.setdefault(r["world"], []).append(r[key])
    m = np.array([np.mean(x) for x in v.values()])
    bs = m[np.random.default_rng(0).integers(0, len(m), (20000, len(m)))].mean(1)
    return float(m.mean()), float(np.median(m)), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def verdicts(rows):
    T, E = "temperature", "hold early"; R = {}
    for b in ["none", "instant V3", "old two-lag P1", "rate before", "two-lag V3"]:
        R["H1 vs " + b] = paired(rows, MAIN, b, T, E)
    R["H2 V3 vs P3"] = paired(rows, MAIN, "bank P3", T, E)
    R["H3 power, vs old two-lag"] = paired(rows, MAIN, "old two-lag P1", "power", E)
    R["H4a live, vs re-visits only"] = paired(rows, LIVE, "revisits live", T, E)
    R["H4b after, vs re-visits only"] = paired(rows, AFTER, "revisits after", T, E)
    R["H5 extra part present, vs none"] = paired(rows, MAIN, "none", T, E, extra=1)
    R["H5 extra part absent, vs none"] = paired(rows, MAIN, "none", T, E, extra=0)
    R["H6 tracked before, vs sensors only"] = paired(rows, BEFORE, MAIN, T, E)
    for k, v in R.items(): v["pass"] = bool(v["hi"] < 0 and (not k.startswith("H1") or v["better"] >= .8 * v["n"]))
    g = lambda arm: np.array([r["D3"] for r in rows if r["arm"] == arm and r["mode"] == T and r["phase"] == E])
    ratio = g(MAIN) / g("none")
    h1 = all(R["H1 vs " + b]["pass"] for b in ["none", "instant V3", "old two-lag P1", "rate before"])
    R["solved"] = dict(H1=h1, median_remaining=float(np.median(ratio)), share_worse=float(np.mean(ratio > 1)), worst_ratio=float(ratio.max()),
                       solved=bool(h1 and np.median(ratio) <= .10 and np.mean(ratio > 1) <= .05))
    return R


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        open("FREEZE.txt", "w").write(digest() + "\n"); print(digest()); sys.exit()
    h = open("FREEZE.txt").read().split()[0]
    assert h == digest(), "files changed after the freeze"
    assert not os.path.exists("results/final_cases.csv"), "the final test was already run"
    from evaluate import run_world
    from estimators import CFG
    seed, rows = int(h[:12], 16), []
    for w in range(40):
        rows += run_world(seed, w, CFG)
    with open("results/final_cases.csv", "w", newline="") as f:
        c = csv.DictWriter(f, rows[0].keys()); c.writeheader(); c.writerows(rows)
    json.dump(verdicts(load()), open("results/final_verdicts.json", "w"), indent=1)
    print(open("results/final_verdicts.json").read())
