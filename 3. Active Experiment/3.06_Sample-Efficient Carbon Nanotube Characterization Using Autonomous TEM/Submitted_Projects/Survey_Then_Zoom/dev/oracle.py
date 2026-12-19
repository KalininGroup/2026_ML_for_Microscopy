# DEV ONLY: uses ground truth for development, never used by the agent
# Development script; excluded from the agent execution path.
"""DEV ONLY (uses truth). Oracle sampling study: raster the stage at one magnification, collect the TRUE outer
diameters of strands seen (deduplicated), and track W1 (score.py's formula) against instrument time scope.t.
Answers: sampling bias of 'strands seen in frames' vs the scorer's kind weights; tubes needed; best mag.

usage: python oracle.py S1 S2 ... --mag 2e4 --frames 40
"""
import argparse, json, pathlib, sys, time, tomllib
import numpy as np
import temtwin

ROOT = pathlib.Path(__file__).resolve().parents[2]
C2 = 21.2
Q = (np.arange(1000) + 0.5) / 1000


def truth_q(text, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    kinds = [k for c in tomllib.loads(text)["cnt"] for k in c["kind"]]
    w, (med, sig) = np.array([k["weight"] for k in kinds]), np.array([k["d"] for k in kinds]).T
    i = rng.choice(len(w), n, p=w / w.sum())
    return np.quantile(np.maximum(med[i] * np.exp(sig[i] * rng.standard_normal(n)), 0.4), Q)


def w1(est, tq):
    return np.abs(np.quantile(est, Q) - tq).mean() if len(est) else np.abs(tq).mean()


def run(sample, mag, frames, exposure, focus, step_frac=1.0, n=512, seed=0):
    text = (ROOT / f"tem_cnt_data/train/{sample}.toml").read_text()
    tq = truth_q(text)
    scope, truth = temtwin.open(f"train-{sample}", samples=[text], n=n, seed=seed)
    scope.set({"mag": mag, "obj.focus": focus, "c2": C2})
    fov = 2e-5 / mag * n
    side = int(np.ceil(np.sqrt(frames)))
    # serpentine raster starting at the origin
    pts = [((i if j % 2 == 0 else side - 1 - i) * fov * step_frac, j * fov * step_frac)
           for j in range(side) for i in range(side)][:frames]
    seen, rows = {}, []
    for k, (x, y) in enumerate(pts):
        if k:
            scope.move_to(x, y)
        f = scope.acquire(exposure)
        o = truth.obs(); c = np.array([o["obs.view_x"], o["obs.view_y"]]); h = f.dx * n / 2
        for t in truth.tubes(*(c - h), *(c + h)):
            seen.setdefault(t["strand"], (t["outer"] * 1e9, t["walls"], t["bundle"]))
        d = np.array([v[0] for v in seen.values()])
        rows.append(dict(frame=k, t=scope.t, n_strands=len(d), w1=w1(d, tq)))
    d = np.array([v[0] for v in seen.values()])
    return dict(sample=sample, mag=mag, dx_nm=2e-5 / mag * 1e9, rows=rows, diam=d.tolist(),
                true_median=float(np.median(tq)), seen_median=float(np.median(d)) if len(d) else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", nargs="+")
    ap.add_argument("--mag", type=float, default=2e4)
    ap.add_argument("--focus", type=float, default=-1e-6)
    ap.add_argument("--frames", type=int, default=36)
    ap.add_argument("--exposure", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--c2", type=float, default=21.2)
    a = ap.parse_args(); C2 = a.c2
    res = []
    for s in a.samples:
        w = time.perf_counter()
        r = run(s, a.mag, a.frames, a.exposure, a.focus)
        last = r["rows"][-1]
        print(f"{s} mag {a.mag:.0e} dx {r['dx_nm']:.2f} nm: t={last['t']:.1f}s strands={last['n_strands']} "
              f"W1={last['w1']:.3f} nm (true med {r['true_median']:.2f}, seen med {r['seen_median']}) "
              f"W1@frames " + " ".join(f"{x['frame']+1}:{x['w1']:.2f}/{x['n_strands']}" for x in r["rows"][::6])
              + f"  wall {time.perf_counter()-w:.0f}s", flush=True)
        res.append(r)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res))
