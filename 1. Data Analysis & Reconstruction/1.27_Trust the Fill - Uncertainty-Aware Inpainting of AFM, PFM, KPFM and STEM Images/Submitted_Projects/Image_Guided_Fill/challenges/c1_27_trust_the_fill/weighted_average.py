"""The simplest fill with an uncertainty: each missing pixel gets the average of the known pixels around it, weighted by distance (a Gaussian weight).
It gets the same help as our method: known pixels hidden under the image's own hole pattern set, image by image, the width of the weight and the std
(the size of the errors at that distance from the nearest known pixel), and one factor per hole type, from the other groups of images, scales the std.
Same 756 practice holes as baselines.py. Needs practice.npz, practice_rows.json, baselines_tuned.json; writes weighted_average.json and
results/practice_baselines.csv. About 5 minutes on 4 processor cores."""
import csv, json, os
from multiprocessing import Pool
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter
from common import *
from baselines import own_test
from evaluate import best_factor
from learn import FOLDS, Practice

WIDTHS = [.5, .7, 1, 1.5, 2.2, 3.3, 5, (.5, 2), (.5, 4), (.7, 3), (1, 4), (2, .7), (4, 1)]      # pixels; two numbers = (across lines, along lines)


def average(z, miss, width):
    """Weighted average of the known pixels; where none is near enough, the weight is made 2, 4, ... 64 times wider."""
    k = (~miss).astype(float); out = np.full_like(z, z[~miss].mean()); todo = np.ones_like(miss)
    for f in (1, 2, 4, 8, 16, 64):
        s = np.broadcast_to(width, 2) * float(f); w = gaussian_filter(k, s); ok = (w > .02) & todo
        out[ok] = (gaussian_filter(z * k, s) / np.maximum(w, 1e-12))[ok]; todo &= ~ok
    return out


def fill(a):
    z, miss = a; test = own_test(miss); both = miss | test; near, dist = edt(both)[test], edt(miss)
    err = [(average(z, both, w) - z)[test] for w in WIDTHS]; b = int(np.argmin([np.mean(e ** 2) for e in err])); e = err[b]
    q = np.unique(np.quantile(near, [0, .25, .5, .75, 1])); n = max(len(q) - 1, 1)                # four classes of distance
    cls = lambda d: np.clip(np.searchsorted(q, d, side="right") - 1, 0, n - 1); c = cls(near)
    sd = np.array([np.sqrt(np.mean((e[c == i] if (c == i).sum() > 30 else e) ** 2)) for i in range(n)])
    return average(z, miss, WIDTHS[b]), sd[cls(dist)]


if __name__ == "__main__":
    p = Practice(load()); use = np.flatnonzero(np.isin(p.host, ["lakes", "blobs", "random_lines"]))
    with Pool(4) as pool: F = pool.map(fill, [(p.z[i].astype(float), p.miss[i]) for i in use], chunksize=8)
    truth = ((p.x - p.c[:, None, None]) / p.s[:, None, None])[use]; rows = []
    for k in KINDS:
        J = np.flatnonzero(p.kind[use] == k); pair = {j: (np.abs(truth[j] - F[j][0])[p.score[use[j]]] / p.range[use[j]], F[j][1][p.score[use[j]]] / p.range[use[j]]) for j in J}
        for f in range(FOLDS):
            g = best_factor([pair[j] for j in J if p.fold[use[j]] != f])
            for j in J[p.fold[use[J]] == f]:
                for n, h in (("weighted average", g), ("weighted average, no factor", 1)):
                    rows.append((n, k, p.set[use[j]], p.id[use[j]], metrics(truth[j], F[j][0], F[j][1] * h, p.score[use[j]])))
    json.dump(rows, open(f"{OUT}/weighted_average.json", "w"))
    rows += json.load(open(f"{OUT}/baselines_tuned.json")) + [r for r in json.load(open(f"{OUT}/practice_rows.json"))["rows"] if r[0] in ("gp", "network")]
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); os.makedirs(here, exist_ok=True)
    with open(f"{here}/practice_baselines.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["metric", "method", *KINDS, "mean", "mean without stopped scans"])
        for q in ("nrmse", "crps", "cov90"):
            for n in dict.fromkeys(r[0] for r in rows):
                v = [np.mean([np.mean([r[4][q] for r in rows if r[:3] == type(r)((n, k, d))]) for d in SETS]) for k in KINDS]
                w.writerow([q, n] + [f"{a:.4f}" for a in (*v, np.mean(v), np.mean(v[:5]))])
    print(open(f"{here}/practice_baselines.csv").read())
    # lead of the Gaussian process in CRPS, 95 % interval: images drawn again within each set (holes of one image are not independent)
    rng = np.random.default_rng(0)
    table = lambda n: {d: np.array([[np.mean([r[4]["crps"] for r in rows if r[0] == n and r[3] == i and r[1] == k]) for k in KINDS] for i in sorted({r[3] for r in rows if r[2] == d})]) for d in SETS}
    G = table("gp"); mean = lambda T, pick: np.mean([T[d][pick[d]].mean() for d in SETS])
    for n in ("weighted average", "weighted average, no factor", "total var., tuned", "biharmonic, tuned"):
        T = table(n); draws = [{d: rng.integers(len(G[d]), size=len(G[d])) for d in SETS} for _ in range(4000)]
        lead = [1 - mean(G, k) / mean(T, k) for k in draws]; every = {d: slice(None) for d in SETS}
        print(f"lead of the Gaussian process over {n}: {1 - mean(G, every) / mean(T, every):.1%} of its CRPS, 95 % interval {np.percentile(lead, 2.5):.1%} to {np.percentile(lead, 97.5):.1%}")
