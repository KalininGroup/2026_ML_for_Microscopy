"""What one survey image knows: every object found against every tube there, on train/. python check_survey.py OUT FIELDS SEED
Detection by diameter, error of the diameter read at 4 nm per pixel, false alarms."""
import itertools, pathlib, sys
import numpy as np, temtwin
from multiprocessing import Pool
from agent import Eyes, fields
from scope_modes import MODES, N
KIT, OUT, NF, SEED = pathlib.Path("../../ext/tem_cnt_data/train"), sys.argv[1], int(sys.argv[2]), int(sys.argv[3])


def inside(a, b, h, c):
    """Length of segment ab inside the square of half side h at c (Liang-Barsky)."""
    p, d, lo, hi = a - c, b - a, 0., 1.
    for k in (0, 1):
        if abs(d[k]) < 1e-15:
            if abs(p[k]) > h: return 0.
            continue
        u, v = sorted(((-h - p[k]) / d[k], (h - p[k]) / d[k])); lo, hi = max(lo, u), min(hi, v)
    return max(hi - lo, 0) * np.hypot(*d)


def one(s):
    import torch; torch.set_num_threads(1); eyes = Eyes(); scope, truth = temtwin.open(f"train-{s}", samples=[(KIT / f"{s}.toml").read_text()], seed=SEED, n=N); T, F = [], []; t0 = scope.t
    for k, (x, y) in enumerate(itertools.islice(fields(), NF)):
        scope.set(MODES["survey"]); scope.move_to(x, y); f = scope.acquire(); o = truth.obs(); c = np.array([o["obs.view_x"], o["obs.view_y"]]); h = f.dx * N / 2; g = {}
        for t in truth.tubes(*(c - h), *(c + h)): g.setdefault(t["bundle"] or t["strand"], []).append(t)
        objs = []
        for ts in g.values():
            L = [(np.array(t["a"])[:2], np.array(t["b"])[:2]) for t in ts]; ln = {}
            for t, (a, b) in zip(ts, L): ln[t["strand"]] = ln.get(t["strand"], 0) + inside(a, b, h, c)
            d = {t["strand"]: t["outer"] * 1e9 for t in ts}; objs.append([L, np.mean(np.log(list(d.values()))), len(d), max(ln.values()), False, 0., max(t["outer"] for t in ts)])
        for q in eyes.objects("survey", f.data, 60):
            p = np.array([c[0] + (q[0] - N / 2) * f.dx, c[1] + (q[1] - N / 2) * f.dx]); best = (1e9, None)
            for j, v in enumerate(objs):
                for a, b in v[0]:
                    u = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-30), 0, 1); e = np.hypot(*(a + u * (b - a) - p)) - v[6] / 2
                    if e < best[0]: best = (e, j)
            hit = best[0] < 40e-9; F.append((int(s[1:]), k, q[2], q[3], q[4], q[5], hit, objs[best[1]][1] if hit else np.nan, objs[best[1]][2] if hit else 0, objs[best[1]][3] * 1e6 if hit else 0))
            if hit: objs[best[1]][4] = True
        T += [(int(s[1:]), k, v[1], v[2], v[3] * 1e6, v[4]) for v in objs if v[3] > 0]
    return T, F, (scope.t - t0) / NF


if __name__ == "__main__":
    with Pool(33) as p: R = p.map(one, [f.stem for f in KIT.glob("*.toml")], chunksize=1)
    T, F = (np.array([r for q in R for r in q[i]], float) for i in (0, 1)); np.savez(OUT, T=T, F=F); print("true objects", len(T), "found", len(F), "seconds per field", np.mean([q[2] for q in R]).round(2), "objects found per field", len(F) / 33 / NF)
    E = (.3, .6, .9, 1.3, 1.8, 2.6, 4, 6, 9, 13, 20, 60); d, n = np.exp(T[:, 2]), T[:, 3]
    for lo, hi in zip(E[:-1], E[1:]):
        for nm, k in (("single", n == 1), ("bundle", n > 1)):
            q = k & (d >= lo) & (d < hi)
            if q.sum() < 8: continue
            f = (F[:, 6] == 1) & (np.exp(F[:, 7]) >= lo) & (np.exp(F[:, 7]) < hi) & ((F[:, 8] == 1) if nm == "single" else (F[:, 8] > 1)); e = F[f, 2] - F[f, 7]
            by = [f"{T[q & (T[:, 4] >= a) & (T[:, 4] < b), 5].mean():.2f}" if (q & (T[:, 4] >= a) & (T[:, 4] < b)).sum() > 4 else "-" for a, b in ((0, .1), (.1, .3), (.3, .8), (.8, 9))]
            print(f"{lo}-{hi} {nm} n {q.sum()} found {T[q, 5].mean():.2f} by length <.1,.3,.8,+ um {by} | detections {f.sum()} bias {np.median(e) if len(e) else 0:+.3f} sd {1.4826*np.median(abs(e-np.median(e))) if len(e) else 0:.3f} |e|>.3 {(abs(e)>.3).mean() if len(e) else 0:.2f} length in field {np.median(T[q,4]):.2f}")
    r = np.exp(F[:, 2])
    for lo, hi in zip(E[:-1], E[1:]):
        q = (r >= lo) & (r < hi)
        if q.sum() > 5: print(f"read {lo}-{hi}: {q.sum()} false {1-F[q,6].mean():.2f} bundle {(F[q,8]>1).mean():.2f} declared err {np.median(F[q,3]):.3f} true 16-50-84 {np.nanpercentile(np.exp(F[q,7]), [16,50,84]).round(2)}")
    print("SURVEY DONE")
