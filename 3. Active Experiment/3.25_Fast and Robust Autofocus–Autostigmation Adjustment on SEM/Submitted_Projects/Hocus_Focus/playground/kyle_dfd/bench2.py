"""Team-rule benchmark of the dfd2 controller on the recorded lattices (night/SCORING.md).

usage: python bench2.py [--days choosing|scoring|all] [--starts N|all] [--set name=value ...] [--out file.json] [-v]
Needs spec_cache2/ (cache2.py). Rules applied here:
  * start image = 1; every new frame = 1; moving back to the final position = 1 if it was not the last frame taken;
  * budget 50 (success within 25 is reported too); exact = final position is the labelled optimum;
  * the controller is never told where the lattice ends. A request up to 2 steps outside returns the nearest edge frame
    and is counted ('outside'); further out ends the episode as a failure ('left').
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import dfd2

HERE = Path(__file__).resolve().parent
CHOOSING = [f"vol_{i:02d}" for i in [*range(1, 8), 14, 15, *range(18, 25), *range(32, 41)]]
SCORING = [f"vol_{i:02d}" for i in [*range(8, 14), 16, 17, *range(25, 32)]]
# frozen after the choosing-day sweeps (v2/sweepA.log, sweepB.log, ablate.log), before any scoring-day run
CFG = dict(budget=50, dz=2, ds=1, keep=11, trust=3.0, rounds=8, sym=0.1, wide=4, shrink=2.5, infl=10.0, sx=2.0, sz=3.0, stig=1, flat=0,
           near=7, sdmax=0.35, batch=3, ties=3, tie=0.2, ring=0)


class Left(Exception):
    pass


class Budget(Exception):
    pass


class World:
    """Replay of one volume, seen by the controller only through look(position) in lattice steps relative to the start."""

    def __init__(self, vol):
        d = np.load(HERE / "spec_cache2" / f"{vol}.npz")
        self.S = {tuple(int(v) for v in k): (p, n, s) for k, p, n, s in zip(d["keys"], d["P"], d["N"], np.load(HERE / "spec_cache2" / f"nv_{vol}.npy"))}
        self.shape, self.opt = np.array(d["shape"]), np.array(d["opt"])

    def reset(self, start, budget):
        self.start, self.budget = np.array(start), budget
        self.seen, self.last, self.n, self.outside = {}, None, 0, 0

    def look(self, rel):
        rel = tuple(int(v) for v in rel)
        if rel in self.seen:
            return self.seen[rel]
        if self.n >= self.budget:
            raise Budget
        p = self.start + rel
        c = np.clip(p, 0, self.shape - 1)
        self.n += 1
        if np.abs(p - c).max() > 2:
            raise Left
        self.outside += bool((p != c).any())
        self.seen[rel] = self.S[tuple(int(v) for v in c)]
        self.last = rel
        return self.seen[rel]


def tetra(c, a, b):
    z, x, y = c
    return [(z + a, x + b, y + b), (z - a, x - b, y + b), (z + a, x - b, y - b), (z - a, x + b, y - b)]


def controller(look, bins, cfg, log=None):
    """Probe pattern -> joint fit -> shrunk jump -> a few frames there -> refit ... -> sharpness tie-break.

    look(p) returns (binned power, binned noise, normalised variance) at p = (z, x, y), in steps from the start.
    Returns the final position.
    """
    prior = dict(dfd2.PRIOR, sym=cfg["sym"])
    frames = {}

    def take(p):
        p = tuple(int(v) for v in p)
        if p not in frames:
            frames[p] = look(p)
        return frames[p]

    def fit(center, wide):
        P = [p for p in frames if frames[p] is not None]  # recorded-only runs: a refused setting gives no frame
        if len(P) > cfg["keep"]:  # local model: only the frames nearest to the current estimate
            P = sorted(P, key=lambda p: float(((np.array(p) - center) ** 2).sum()))[: cfg["keep"]]
        zs = [p[0] for p in P]
        z0 = [min(zs) - 3, min(zs) - 1, np.mean(zs), max(zs) + 1, max(zs) + 3] if wide else [center[0] - 1, center[0] + 1]
        S = [frames[p][:2] for p in P]
        if cfg["sx"] > 0:
            return dfd2.fit_optimum(P, S, bins, (0, 0, 0), np.unique(z0), prior, sx=cfg["sx"], sz=cfg["sz"], infl=cfg["infl"])
        return dfd2.joint_fit(P, S, bins, z_starts=np.unique(z0), prior=prior)

    if cfg["flat"]:  # ablation: v1's flat noise level (highest ring, per direction) instead of N(fx)
        ang = np.exp(1j * np.arctan2(2 * bins.fxy, bins.fxx - bins.fyy))
        top = np.flatnonzero(bins.fr > 0.37)
        near_top = top[np.argmin(np.abs(ang[:, None] - ang[top][None]), 1)]
        look0 = look
        look = lambda p: (lambda s: (s[0], s[1][near_top], s[2]))(look0(p))
    c = (0, 0, 0)
    take(c)
    for p in tetra(c, cfg["dz"], cfg["ds"]):
        take(p)
    est = np.zeros(3)
    centres = {c: 1}
    for r in range(cfg["rounds"]):
        f = fit(est, r < cfg["wide"])
        here = np.array(c, float)
        if cfg["sx"] > 0:  # the prior is already inside the fit
            est = f.opt
        elif cfg["shrink"] > 0:  # distrust uncertain jumps: prior N(0, shrink^2) on the move, fit covariance inflated
            S0 = np.diag([2.0 * cfg["shrink"], cfg["shrink"], cfg["shrink"]]) ** 2
            est = here + S0 @ np.linalg.solve(S0 + cfg["infl"] * f.cov + 1e-6 * np.eye(3), np.clip(f.opt - here, -50, 50))
        else:
            est = f.opt
        est = here + np.clip(np.nan_to_num(est - here), -cfg["trust"], cfg["trust"])
        if not cfg["stig"]:  # ablation: no stigmator jump, the finishing ring has to find it
            est[1:] = here[1:]
        new = tuple(int(v) for v in np.round(est))
        sd = (f.sd if cfg["stig"] else f.sd[:1]).max() * (1 if cfg["sx"] > 0 else np.sqrt(cfg["infl"]))
        if log is not None:
            log.append((c, f.opt.copy(), f.sd.copy(), f.k, f.chi, len(frames), est.copy()))
        near = sum(max(abs(p[0] - new[0]) / 2, abs(p[1] - new[1]) / 2, abs(p[2] - new[2]) / 2) <= 1 for p in frames if frames[p] is not None)
        if near >= cfg["near"] and sd < cfg["sdmax"]:
            c = new
            break
        # next frames: the new centre, then pattern points around it that are still missing
        c = new
        todo = [p for p in [c] + tetra(c, cfg["dz"], cfg["ds"]) if p not in frames]
        if not todo:
            todo = [p for p in tetra(c, -cfg["dz"], cfg["ds"]) if p not in frames]
        if not todo:
            break
        for p in todo[: cfg["batch"]]:
            take(p)
    # tie-break: the fit places the optimum between lattice points; where it is close to half-way, compare the two
    for _ in range(cfg["ties"]):
        moved = False
        d = est - np.array(c)
        for a in np.argsort(-np.abs(d)):
            if abs(d[a]) < cfg["tie"] and not cfg["ring"]:
                continue
            for s in (1, -1) if cfg["ring"] else (1,):
                q = list(c)
                q[a] += s * (1 if d[a] >= 0 else -1)
                tq, tc = take(q), take(c)
                if tq is not None and (tc is None or tq[2] > tc[2]):
                    c, moved = tuple(q), True
                    break
        if not moved:
            break
    return c


def run(args):
    vol, cfg, starts = args
    W, B = World(vol), dfd2.Bins()
    keys = sorted(W.S)
    if starts != "all":
        keys = [keys[i] for i in np.random.default_rng(0).choice(len(keys), min(int(starts), len(keys)), replace=False)]
    out = []
    for s in keys:
        W.reset(s, cfg["budget"])
        left = False
        try:
            fin = controller(W.look, B, cfg)
            n = W.n + (tuple(fin) != W.last)
            p = W.start + fin
            if n > cfg["budget"]:
                p = None
        except Left:
            p, n, left = None, W.n, True
        except Budget:
            p, n = None, cfg["budget"]
        e = (9, 9, 9) if p is None else tuple(int(v) for v in p - W.opt)
        out.append((*s, *e, n, W.outside, int(left)))
    return vol, np.array(out)


def table(R, title):
    """R: list of (vol, array[start3, err3, steps, outside, left])"""
    w = np.array([len(a) for _, a in R])
    M = np.array([[(a[:, 3:6] == 0).all(1).mean(), ((a[:, 3:6] == 0).all(1) & (a[:, 6] <= 25)).mean(), a[:, 6].mean(), (a[:, 7] > 0).mean(), a[:, 8].mean(),
                   (np.abs(a[:, 3:6]).max(1) <= 1).mean()] for _, a in R])
    f = lambda m: f"exact {100*m[0]:5.1f}% (within 25: {100*m[1]:5.1f}%) images {m[2]:5.2f} | within 1 step {100*m[5]:5.1f}% | used an outside frame {100*m[3]:4.1f}% | left {100*m[4]:.2f}%"
    print(f"{title}: {w.sum()} starts, {len(R)} volumes\n  per start : {f(np.average(M, axis=0, weights=w))}\n  per volume: {f(M.mean(0))}", flush=True)
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", default="choosing", choices=["choosing", "scoring", "all"])
    ap.add_argument("--vols", nargs="*")
    ap.add_argument("--starts", default="60")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--out")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    cfg = dict(CFG)
    for kv in a.set:
        k, v = kv.split("=")
        assert k in cfg, k
        cfg[k] = type(cfg[k])(float(v)) if not isinstance(cfg[k], str) else v
    vols = a.vols or {"choosing": CHOOSING, "scoring": SCORING, "all": sorted(CHOOSING + SCORING)}[a.days]
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        R = list(ex.map(run, [(v, cfg, a.starts) for v in vols]))
    for name, g in (("choosing", CHOOSING), ("scoring", SCORING), ("all", vols)):
        r = [x for x in R if x[0] in g]
        if r and (name != "all" or a.days == "all"):
            M = table(r, name + " " + " ".join(a.set))
    if a.v:
        for (v, x), m in zip(r, M):
            print(f"{v} exact {100*m[0]:5.1f} in25 {100*m[1]:5.1f} images {m[2]:5.1f} outside {100*m[3]:5.1f} left {100*m[4]:.1f}")
    print(f"  {time.time()-t:.0f} s")
    if a.out:
        Path(a.out).write_text(json.dumps({v: x.tolist() for v, x in R}))


if __name__ == "__main__":
    main()
