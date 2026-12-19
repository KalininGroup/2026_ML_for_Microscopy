"""Paired A-vs-C comparison, phase 2 (run against the c/inference tree): C alone vs C fed A's axes.

    PYTHONPATH=$HOME/ch-c-inference/src python scripts/ac_run_c.py runs/ac_9801.json

Phase 1 (`scripts/ac_export.py`, a/axis-fit tree) wrote the bank: map hashes, truth, true axes,
module A's fitted axes and module A's own shipped prediction. This regenerates the identical items
(simulate.py and interfaces.py are byte-identical on both branches; every map hash is checked) and
runs C's `CascadeMatcher.infer` in three arms on each item:

    C       infer(pe)                      C alone, as shipped on c/inference
    C+A     infer(pe, axes=A's fitted)     A's axes added as an extra start to C's axis search
    C+true  infer(pe, axes=true axes)      ceiling: the most any seed can buy C

plus A's own pipeline from phase 1 as a reference column.

Reading rule, written before the first run (D-026 paired, D-027 do-no-harm):
  * A's axes earn their place in C's pipeline only if C+A beats C by >= +2 net near-hit items
    with no (level, profile) cell at <= -2.
  * If C+true does not beat C either, no seed can help, and A's value to C is not in the seed.
  * Exact hits and cover2s are reported but do not decide (near-hit is the score).
"""
import hashlib, json, sys, time
from multiprocessing import Pool
import numpy as np

from ch_team import simulate
from ch_team.interfaces import AxisFit

LEVELS = ("easy", "medium", "hard")
PROFILES = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")
WEIGHTS = {"easy": 1, "medium": 2, "hard": 3}
ARMS = ("C", "C+A", "C+true")
_M = None


def map_hash(pe):
    return hashlib.sha1(np.ascontiguousarray(pe["didv"], dtype=np.float64).tobytes()).hexdigest()[:16]


def _init():
    global _M
    from ch_team.inference import CascadeMatcher
    _M = CascadeMatcher()


def _run(job):
    pe, a_axes, t_axes = job
    out = {}
    for arm, ax in (("C", None), ("C+A", AxisFit(**a_axes)), ("C+true", AxisFit(**t_axes))):
        t = time.time()
        pred, _ = _M.infer(pe, axes=ax)
        out[arm] = dict(theta=float(pred.theta), eps=float(pred.eps), w0w1=float(pred.w0w1),
                        theta_sigma=pred.theta_sigma, eps_sigma=pred.eps_sigma, s=time.time() - t)
    return out


def score(p, t):
    dt, de = abs(p["theta"] - t["theta"]), abs(p["eps"] - t["eps"])
    same_w = abs(p["w0w1"] - t["w0w1"]) < 1e-6
    near = int(dt <= 0.021 and de <= 1.0001 and same_w)
    exact = int(dt < 1e-6 and de < 1e-6 and same_w)
    cov = None
    if p.get("theta_sigma") is not None and p.get("eps_sigma") is not None:
        cov = int(dt <= 2 * p["theta_sigma"] + 1e-9 and de <= 2 * p["eps_sigma"] + 1e-9)
    return near, exact, cov


def main():
    bank = json.load(open(sys.argv[1]))
    rows = bank["rows"]
    t0 = time.time()
    jobs = []
    for li, l in enumerate(LEVELS):
        for pi, p in enumerate(PROFILES):
            items = simulate.draw(bank["per_cell"], l, p, seed=bank["seed"] + 101 * li + 17 * pi)
            mine = [r for r in rows if r["level"] == l and r["profile"] == p]
            for it, r in zip(items, mine):
                assert map_hash(it.pe) == r["map"], f"item mismatch {l}/{p}/{r['k']}"
                jobs.append((it.pe, r["a_axes"], r["true_axes"]))
    assert len(jobs) == len(rows)
    print(f"{len(jobs)} items regenerated, all map hashes match phase 1", flush=True)
    with Pool(7, initializer=_init) as pool:
        res = pool.map(_run, jobs, chunksize=4)
    wall = time.time() - t0

    lev = np.array([r["level"] for r in rows]); prof = np.array([r["profile"] for r in rows])
    S = {"A": [score(r["a_pred"], r["truth"]) for r in rows]}
    for arm in ARMS:
        S[arm] = [score(x[arm], r["truth"]) for x, r in zip(res, rows)]
    near = {k: np.array([s[0] for s in v]) for k, v in S.items()}
    exact = {k: np.array([s[1] for s in v]) for k, v in S.items()}

    def wtd(h):
        return sum(WEIGHTS[l] * h[lev == l].mean() for l in LEVELS) / sum(WEIGHTS.values())

    print(f"\nseed {bank['seed']}, n = {len(rows)} ({bank['per_cell']}/cell), A fit hash {bank['fit_hash']}, "
          f"wall {wall:.0f} s\n")
    print("arm      near e/m/h            weighted  exact e/m/h           cover2s  mean s/item")
    for k in ("A",) + ARMS:
        cov = [s[2] for s in S[k] if s[2] is not None]
        sec = np.mean([x[k]["s"] for x in res]) if k in ARMS else np.mean([r["a_pred"]["match_s"] for r in rows])
        print(f"{k:<8} " + " ".join(f"{near[k][lev == l].mean():.3f}" for l in LEVELS)
              + f"   {wtd(near[k]):.3f}    " + " ".join(f"{exact[k][lev == l].mean():.3f}" for l in LEVELS)
              + f"   {np.mean(cov) if cov else float('nan'):.3f}    {sec:.2f}"
              + ("   (A axis fit time not included)" if k == "A" else ""))

    print("\npaired vs C (net near items, net exact items, worst cell near):")
    for k in ("A", "C+A", "C+true"):
        d = near[k] - near["C"]
        worst = min((d[(lev == l) & (prof == p)].sum(), f"{l}/{p}") for l in LEVELS for p in PROFILES)
        print(f"  {k:<7} near {int(d.sum()):+d}   exact {int((exact[k] - exact['C']).sum()):+d}   "
              f"worst cell {int(worst[0]):+d} {worst[1]}")

    print("\nper cell near misses (A / C / C+A / C+true):")
    for l in LEVELS:
        for p in PROFILES:
            m = (lev == l) & (prof == p)
            print(f"  {l:<6} {p:<14} " + " / ".join(str(int((1 - near[k][m]).sum())) for k in ("A",) + ARMS))

    d = near["C+A"] - near["C"]
    worst = min(d[(lev == l) & (prof == p)].sum() for l in LEVELS for p in PROFILES)
    verdict = "A's axes help C" if d.sum() >= 2 and worst > -2 else "A's axes do not measurably help C"
    print(f"\npre-registered reading: {verdict}")
    json.dump(dict(bank=sys.argv[1], results=res), open(sys.argv[1].replace(".json", "_c.json"), "w"))


if __name__ == "__main__":
    main()
