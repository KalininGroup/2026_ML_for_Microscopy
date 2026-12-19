"""Tip-wear alarm. Wear must show across the lines (tip_y) and along them (tip_x); feedback changes show in blur_nm. Writes results/wear.json."""
import json, os, sys, multiprocessing as mp, numpy as np, twin, afmq
SEED = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 700_000
NREF, LIMIT, K = 5, 5.7, 0.75            # reference scans; limit from a Monte Carlo of normal scatter, 5% false alarms in 25 scans
N = 12; KINDS = ("stable", "drift slower", "drift faster", "wear", "wear + slower", "wear + faster", "wear + noise", "noise", "double tip"); KEYS = ("tip_x", "tip_y", "sharp_raw", "blur_nm", "corr", "Q", "rq", "loop_misfit", "double_tip")

def cusum(x, sd):
    """Falling CUSUM in units of the normal scan-to-scan scatter sd."""
    x = np.asarray(x, float); z = np.nan_to_num((x[:NREF].mean() - x) / sd); s = np.zeros(len(x))
    for i in range(NREF, len(x)): s[i] = max(0, s[i - 1] + z[i] - K)
    return s

def changed(x, by=0.10):
    """Feedback blur moved by 10% or more from the reference scans, as a median of 3 scans. Smaller changes do not matter in practice."""
    x = np.asarray(x, float); m = np.array([np.median(x[max(0, i - 2):i + 1]) for i in range(len(x))]); y = np.abs(m / x[:NREF].mean() - 1) > by; y[:NREF] = False; return y

def series(kind, loop, seed, n=30):
    """A new area in every scan. Changes start at scan 10."""
    r = np.random.default_rng(seed); out = {k: [] for k in KEYS}; base = r.uniform(.04, .08); L0 = r.uniform(9, 25)
    for i in range(n):
        u = max(0, i - 9) / (n - 10); R = 8 * (5 ** u if "wear" in kind else 1); nz = base * (3 ** u if "noise" in kind else 1) * r.uniform(.9, 1.1)
        h = 1 + u * (.3 * ("slower" in kind) - .3 * ("faster" in kind)); kw = dict(blur=L0 * h) if loop == "first" else dict(gain=1.2 / h)
        z = twin.surface(seed * 1000 + i, rq=.3 * r.normal(1, .01), corr=7 * r.normal(1, .02)); f, b = twin.scan(z, R=R, noise=nz, pink=.05, seed=seed * 1000 + i, hyst=0, double=(14, 14, .1) if kind == "double tip" and i >= 10 else None, **kw)
        s = afmq.score(f, b, 1000); s["rq"] = afmq.flatten(f).std()
        for k in KEYS: out[k].append(s[k])
    return out

def twice(m):
    """Two warnings in a row. A single scan warns by mistake about once in 200 scans."""
    return m & np.r_[False, m[:-1]]

def first(m): return int(np.argmax(m)) if m.any() else None

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True); jobs = [(k, l, SEED + 10_000 * a + 1000 * j + q) for a, l in enumerate(("first", "second")) for j, k in enumerate(KINDS) for q in range(N * (2 if k == "stable" else 1))]
    if "--again" in sys.argv: R = json.load(open("results/wear_runs.json"))["runs"]          # only redo the verdicts
    else:
        with mp.get_context("spawn").Pool(int(os.environ.get("NP", 5))) as p: R = p.starmap(series, jobs, 1)
        json.dump(dict(jobs=jobs, runs=R), open("results/wear_runs.json", "w"))
    res = {}
    for l in ("first", "second"):
        st = [r for j, r in zip(jobs, R) if j[:2] == ("stable", l)]; sd = {k: float(np.mean([np.std(r[k], ddof=1) for r in st[:N]])) for k in KEYS}; res[l] = dict(sd=sd)
        for k in KINDS:
            rr = [r for j, r in zip(jobs, R) if j[:2] == (k, l)][-N:]; c = lambda r, q: cusum(r[q], sd[q]) > LIMIT; o = {}
            o["verdict: tip"] = [first(c(r, "tip_y") & (c(r, "tip_x") | (np.array(r["loop_misfit"]) > .08))) for r in rr]; o["verdict: feedback"] = [first(changed(r["blur_nm"])) for r in rr]
            o["verdict: double tip"] = [first(twice(np.array(r["double_tip"]) > afmq.PEAK)) for r in rr]
            for q in ("tip_x", "tip_y", "sharp_raw", "corr", "rq"): o[q + " alone"] = [first(c(r, q)) for r in rr]
            res[l][k] = o; print(l, k, {q: (sum(a is not None for a in v), float(np.median([a for a in v if a is not None])) if any(a is not None for a in v) else None) for q, v in o.items()}, flush=True)
    json.dump(res, open("results/wear.json", "w"))
