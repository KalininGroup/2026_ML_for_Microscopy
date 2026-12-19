"""Are the simple baselines weak only because nobody tuned them? Total variation and biharmonic filling on the same practice holes, now
with the help that the Gaussian process gets: known pixels are hidden under the image's own hole pattern, and this test sets, image by
image, how strongly total variation may also smooth the noise of the known pixels, and the size of the std.
Needs practice.npz (learn.py prepare) and practice_rows.json (evaluate.py practice); writes baselines_tuned.json. A few minutes on a GPU."""
import json
from multiprocessing import Pool
from common import *
from evaluate import NAMES, best_factor
from learn import FOLDS, Practice

LAM = [np.inf, 20., 10., 5., 2.5, 1.2]      # weight of the known pixels; infinite = they are kept exactly, as in evaluate.py


def own_test(miss):
    """The hidden pixels of gp_auto in common.py."""
    own = miss[::-1] | miss[:, ::-1] if miss.mean() < .12 else np.roll(miss, 1, 0) if miss.any(1).mean() > .99 else miss[::-1]
    return own & ~miss


@torch.no_grad()
def tv_batch(z, miss, start, lam, steps=1500, size=48):
    out = []
    for b in range(0, len(z), size):
        f, m, u = (torch.tensor(np.asarray(a[b:b + size]), device=DEV) for a in (z, miss, start)); f, u = f.float(), u.float(); t = .35
        l = torch.tensor(np.asarray(lam[b:b + size]), device=DEV).float()[:, None, None]; keep = torch.where(torch.isinf(l), 1., t * l / (1 + t * l)) * ~m
        v = u.clone(); py, px = torch.zeros_like(u), torch.zeros_like(u)
        for _ in range(steps):
            py[:, :-1] += t * v.diff(dim=1); px[:, :, :-1] += t * v.diff(dim=2)
            n = torch.hypot(py, px).clamp(min=1); py /= n; px /= n
            d = py + px; d[:, 1:] -= py[:, :-1]; d[:, :, 1:] -= px[:, :, :-1]
            w = u + t * d; w = w + keep * (f - w); v = 2 * w - u; u = w
        out.append(u.cpu().numpy())
    return np.concatenate(out).astype(float)


def bih(a):
    z, m = a; b = biharmonic(z, m); return np.clip(b, z[~m].min(), z[~m].max())      # never outside the range of the known pixels


if __name__ == "__main__":
    p = Practice(load()); use = np.flatnonzero(np.isin(p.host, ["lakes", "blobs", "random_lines"])); z = p.z[use].astype(float); miss = p.miss[use]
    truth = ((p.x - p.c[:, None, None]) / p.s[:, None, None])[use]; test = np.stack([own_test(m) for m in miss]); both = miss | test
    with Pool(8) as pool: B, Bt = (np.stack(pool.map(bih, zip(z, m), chunksize=8)) for m in (miss, both))
    err = lambda u: np.array([np.sqrt(np.mean((a - b)[t] ** 2)) for a, b, t in zip(u, z, test)])
    E = np.stack([err(tv_batch(z, both, Bt, np.full(len(z), l))) for l in LAM], 1); lam = np.array(LAM)[E.argmin(1)]
    T = tv_batch(z, miss, B, lam); T0 = tv_batch(z, miss, B, np.full(len(z), np.inf)); T4 = tv_batch(z[::9], miss[::9], B[::9], lam[::9], 6000)
    print("total variation, 1500 against 6000 steps: largest RMS difference in the scored pixels (image std = 1)", max(np.sqrt(np.mean((a - b)[s] ** 2)) for a, b, s in zip(T[::9], T4, p.score[use][::9])))
    print("chosen weight by set", {d: {str(l): int(np.sum(lam[p.set[use] == d] == l)) for l in LAM} for d in SETS})
    rows = []
    for n, U, S in (("biharmonic, tuned", B, err(Bt)), ("total var., as in evaluate.py", T0, np.full(len(z), .3)), ("total var., tuned", T, E.min(1))):
        for k in KINDS:
            J = np.flatnonzero(p.kind[use] == k); e = {j: (np.abs(truth[j] - U[j])[p.score[use[j]]] / p.range[use[j]], np.full(p.score[use[j]].sum(), S[j]) / p.range[use[j]]) for j in J}
            for f in range(FOLDS):
                g = best_factor([e[j] for j in J if p.fold[use[j]] != f])
                rows += [(n, k, p.set[use[j]], p.id[use[j]], metrics(truth[j], U[j], np.full((256, 256), S[j] * g), p.score[use[j]])) for j in J if p.fold[use[j]] == f]
    json.dump(rows, open(f"{OUT}/baselines_tuned.json", "w"))
    rows += [r for r in json.load(open(f"{OUT}/practice_rows.json"))["rows"] if r[0] in ("gp", "network")]
    cell = lambda n, k, q: np.mean([np.mean([r[4][q] for r in rows if r[0] == n and r[1] == k and r[2] == d]) for d in SETS])
    for q in ("nrmse", "crps", "cov90"):
        for n in dict.fromkeys(r[0] for r in rows):
            v = [cell(n, k, q) for k in KINDS]; print(f"{q:6s}{n:31s}" + "".join(f"{a:9.4f}" for a in v) + f"  mean {np.mean(v):.4f}  without stopped scans {np.mean(v[:5]):.4f}")
