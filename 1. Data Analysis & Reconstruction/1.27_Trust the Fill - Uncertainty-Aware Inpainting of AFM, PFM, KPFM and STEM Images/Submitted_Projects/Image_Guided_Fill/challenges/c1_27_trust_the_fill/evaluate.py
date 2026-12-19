"""python evaluate.py practice   table on practice holes; every image is judged by the network that never saw its block
python evaluate.py choice     from the saved practice results: network or Gaussian process? how often is the std too small? how much of the error is noise?
python evaluate.py classical  biharmonic, total variation and GP fills of the 122 challenge images
python evaluate.py fill       fill the 122 challenge images: outputs/1.27/fills_{biharm,tv,gp,net}.npz"""
import json, sys
from multiprocessing import Pool
import numpy as np, torch
from common import *
from learn import FOLDS, Net, Practice, apply, folds, tensors

NAMES = ["nrmse", "ssim", "pearson", "crps", "calib", "cov90", "ue"]
Z = {}


def nets(): 
    for f in range(FOLDS):
        n = Net().to(DEV); n.load_state_dict(torch.load(f"{OUT}/net{f}.pt", map_location=DEV)); n.eval(); yield n


def best_factor(pairs):
    """One factor on the std per hole type: the one with the lowest mean CRPS."""
    g = np.geomspace(.3, 4, 40)
    return g[np.argmin(np.mean([[crps(e, s * f).mean() for f in g] for e, s in pairs], 0))]


def simple(a): return biharmonic(*a), total_variation(*a)


def classical(a):
    torch.set_num_threads(1); return *simple(a), *gp_auto(*a)


def practice_table():
    ims = load(); p = Practice(ims); N = list(nets())
    use = np.flatnonzero(np.isin(p.host, ["lakes", "blobs", "random_lines"]))       # hosts that are nearly complete
    with Pool(4) as pool: B = pool.map(simple, [(p.x[i], p.miss[i]) for i in use], chunksize=4)
    pred = {"biharmonic": {}, "total var.": {}, "gp": {}, "network": {}}
    for i, (b, v) in zip(use, B):
        pred["biharmonic"][i] = ((b - p.c[i]) / p.s[i], np.full((256, 256), .3))
        pred["total var."][i] = ((v - p.c[i]) / p.s[i], np.full((256, 256), .3))
        pred["gp"][i] = (p.gm[i].astype(float), p.gs[i].astype(float))
        z, m, gm, gs, _ = tensors(p, [i]); mu, sd = apply(N[p.fold[i]], z, m, gm, gs)
        pred["network"][i] = (mu[0, 0].cpu().numpy().astype(float), sd[0, 0].cpu().numpy().astype(float))
    truth = {i: (p.x[i] - p.c[i]) / p.s[i] for i in use}
    fac = {}; rows = []
    for n in ("biharmonic", "total var.", "gp"):
        for k in KINDS:
            pr = {i: (np.abs(truth[i] - pred[n][i][0])[p.score[i]] / p.range[i], pred[n][i][1][p.score[i]] / p.range[i]) for i in use if p.kind[i] == k}
            for f in range(FOLDS): fac[n, k, f] = best_factor([v for i, v in pr.items() if p.fold[i] != f])
            fac[n, k, "all"] = best_factor(list(pr.values()))
    for n in pred:
        for i in use:
            mu, sd = pred[n][i]; rows.append((n, p.kind[i], p.set[i], p.id[i], metrics(truth[i], mu, sd * fac.get((n, p.kind[i], p.fold[i]), 1), p.score[i])))
            if n == "gp": rows.append(("gp, raw std", p.kind[i], p.set[i], p.id[i], metrics(truth[i], mu, sd, p.score[i])))
    json.dump({"rows": rows, "factor": {f"{n}/{k}": fac[n, k, "all"] for n in ("biharmonic", "total var.", "gp") for k in KINDS}}, open(f"{OUT}/practice_rows.json", "w"))
    show(rows)


def show(rows):
    print(len({(r[3]) for r in rows}), "host images;", len(rows) // 5, "practice holes. Mean over the five sets, then over the hole types")
    print(f"{'':16s}{'method':14s}" + "".join(f"{n:>9s}" for n in NAMES))
    M = ["biharmonic", "total var.", "gp, raw std", "gp", "network"]
    cell = lambda n, k: np.mean([np.mean([[r[4][m] for m in NAMES] for r in rows if r[0] == n and r[1] == k and r[2] == d], 0) for d in SETS if any(r[1] == k and r[2] == d for r in rows)], 0)
    T = {(n, k): cell(n, k) for n in M for k in KINDS}
    for k in KINDS + ["ALL"]:
        for n in M: print(f"{k:16s}{n:14s}" + "".join(f"{v:9.4f}" for v in (T[n, k] if k != "ALL" else np.mean([T[n, j] for j in KINDS], 0))))
    c = {n: {(r[3], r[1], j): r[4] for j, r in enumerate([q for q in rows if q[0] == n])} for n in M}
    for d in SETS:
        print(d, {n: round(float(np.mean([np.mean([r[4]["crps"] for r in rows if r[0] == n and r[1] == k and r[2] == d]) for k in KINDS])), 4) for n in M})
    for k in KINDS:      # paired by image, because holes of one image are not independent
        a = {}
        for (i, kk, j), v in c["gp"].items():
            if kk == k: a.setdefault(i, []).append(c["network"][i, kk, j]["crps"] / v["crps"])
        a = np.log([np.mean(v) for v in a.values()]); print(f"{k:15s} CRPS network / gp: {np.exp(a.mean()):.3f} (x/ {np.exp(a.std(ddof=1) / len(a) ** .5):.3f}), better on {np.mean(a < 0):.0%} of {len(a)} images")


def choice():
    rows = json.load(open(f"{OUT}/practice_rows.json"))["rows"]; rng = np.random.default_rng(0)
    for q in ("crps", "nrmse"):
        D = {}                                   # per image: network minus GP, mean over the hole types
        for r in rows:
            if r[0] in ("gp", "network"): D.setdefault(r[2], {}).setdefault(r[3], []).append(r[4][q] * (1 if r[0] == "network" else -1) / 12)
        D = [np.array([sum(v) for v in d.values()]) for d in D.values()]; g = np.mean([np.mean([r[4][q] for r in rows if r[0] == "gp" and r[2] == d]) for d in SETS])
        b = [np.mean([rng.choice(d, len(d)).mean() for d in D]) for _ in range(4000)]
        print(f"{q}: network against GP {np.mean([d.mean() for d in D]) / g:+.1%}, 95 % interval over images {np.percentile(b, 2.5) / g:+.1%} to {np.percentile(b, 97.5) / g:+.1%}")
    for k in KINDS + [None]:
        c = np.array([r[4]["cov90"] for r in rows if r[0] == "gp" and k in (None, r[1])]); print(f"{k or 'all':15s} GP: {np.mean(c < .8):.0%} of {len(c)} practice holes have less than 80 % of the truth inside the 90 % interval")
    p = Practice(load())                         # noise variance: jump of the covariance at zero shift, along the fast scan direction
    for d in SETS:
        s = []
        for i in np.flatnonzero((p.set == d) & np.isin(p.host, ["lakes", "blobs", "random_lines"]) & np.isin(p.kind, ["lakes", "blobs", "random_lines"])):
            z, m = p.z[i].astype(float), ~p.miss[i]; a, b = (np.mean((z * np.roll(z, j, 1))[m & np.roll(m, j, 1)]) for j in (1, 2))
            s.append((np.mean(z[m] ** 2) - 2 * a + b) / np.mean(((p.x[i] - p.c[i]) / p.s[i] - p.gm[i])[p.score[i]] ** 2))
        print(f"{d}: noise is about {max(np.median(s), 0):.0%} of the squared GP error (median of {len(s)} holes)")


def classical_fills():
    ims = load()
    with Pool(4) as pool: R = pool.map(classical, [(i["x"], i["miss"]) for i in ims], chunksize=1)
    np.savez(f"{OUT}/classical.npz", fills=np.array([r[:4] for r in R]), filled=[r[4] for r in R])
    print("smooth-image covariance chosen:", {d: f"{sum(r[4] for r, i in zip(R, ims) if i['dataset'] == d)}/{sum(i['dataset'] == d for i in ims)}" for d in SETS})


def fill():
    ims = load(); fo = folds(ims); fac = json.load(open(f"{OUT}/practice_rows.json"))["factor"]; N = list(nets())
    R = np.load(f"{OUT}/classical.npz")["fills"]
    S = {"biharm": {}, "tv": {}, "gp": {}, "net": {}}
    for im, (b, v, gm, gs) in zip(ims, R):
        i, x, m = im["id"], im["x"], im["miss"]; c, s = x[~m].mean(), x[~m].std(); k = im["kind"]
        t = lambda a: torch.from_numpy(np.float32(a))[None, None].to(DEV)
        mu, sd = apply(N[fo[i]], t(np.where(m, 0, (x - c) / s)), torch.from_numpy(m)[None, None].to(DEV), t((gm - c) / s), t(gs / s).clamp(min=1e-4))
        for n, a, u in (("biharm", b, np.full(x.shape, .3 * s * fac[f"biharmonic/{k}"])),
                        ("tv", v, np.full(x.shape, .3 * s * fac[f"total var./{k}"])), ("gp", gm, gs * fac[f"gp/{k}"]),
                        ("net", mu[0, 0].cpu().numpy() * s + c, sd[0, 0].cpu().numpy() * s)):
            S[n][i + "__mean"], S[n][i + "__std"] = np.where(m, a, x), np.where(m, u, 0)
    for n in S: np.savez_compressed(f"{OUT}/fills_{n}.npz", **S[n])


if __name__ == "__main__": {"classical": classical_fills, "practice": practice_table, "fill": fill, "choice": choice}[sys.argv[1]]()
