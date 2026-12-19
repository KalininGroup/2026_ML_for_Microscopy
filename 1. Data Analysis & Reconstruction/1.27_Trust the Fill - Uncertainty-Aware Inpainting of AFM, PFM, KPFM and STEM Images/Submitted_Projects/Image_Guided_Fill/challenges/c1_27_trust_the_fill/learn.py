"""A small network that corrects the Gaussian-process fill and its std.
  python learn.py prepare MINUTES    practice holes + GP fills, saved to outputs/1.27/practice.npz
  python learn.py train FOLD MINUTES train without the images of FOLD (0..4); those are only used for testing
Trained only on known pixels of the masked images that everybody receives."""
import sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *

FOLDS = 5


def folds(images):
    """Images of the same place (twins.py) stay together; groups go, largest first, to the fold with fewest images of that set."""
    g = json.load(open(f"{OUT}/groups.json")); f = {}
    for n, d in enumerate(SETS):
        G = {}
        for i in images:
            if i["dataset"] == d: G.setdefault(g[i["id"]], []).append(i["id"])
        count = [0] * FOLDS
        for ids in sorted(G.values(), key=len, reverse=True):
            q = int(np.argmin(count)); count[q] += len(ids); f.update({i: (q + n) % FOLDS for i in ids})
    return f


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())


class Net(nn.Module):
    """In: known image (0 in holes), mask, GP mean, log GP std. Out: correction in units of the GP std, and a log factor on the std.
    The last layer starts at zero, so training starts exactly from the GP."""
    def __init__(s, c=(32, 64, 128, 192, 256)):
        super().__init__()
        s.inp = block(4, c[0]); s.down = nn.ModuleList([block(a, b) for a, b in zip(c, c[1:])])
        s.up = nn.ModuleList([block(a + b, b) for a, b in zip(c[:0:-1], c[-2::-1])])
        s.head = nn.Conv2d(c[0], 2, 1); nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)

    def forward(s, z, miss, gm, gs):
        h = [s.inp(torch.cat([z * ~miss, miss.float(), gm, torch.where(miss, gs.log(), 0.)], 1))]
        for d in s.down: h.append(d(F.max_pool2d(h[-1], 2)))
        y = h.pop()
        for u in s.up: y = u(torch.cat([F.interpolate(y, scale_factor=2), h.pop()], 1))
        o = s.head(y)
        return gm + gs * 3 * torch.tanh(o[:, :1] / 3), gs * torch.exp(2 * torch.tanh(o[:, 1:] / 2))


def loss_fn(mu, sd, z, score, rng_):
    """Mean CRPS / data range per image: the organisers' score for accuracy and uncertainty together."""
    u = (z - mu) / sd
    c = sd * (u * torch.erf(u / 2 ** .5) + (2 / np.pi) ** .5 * torch.exp(-u * u / 2) - np.pi ** -.5)
    return ((c * score).sum((1, 2, 3)) / score.sum((1, 2, 3)) / rng_).mean()


def prepare(minutes, rounds=2):
    """Stops after `minutes` and goes on from the saved parts when called again."""
    import pickle
    f = f"{OUT}/practice_auto.pkl"; rec = pickle.load(open(f, "rb")) if os.path.exists(f) else {}
    ims = load(); t = time.time()
    for r in range(rounds):
        for n, (h, k, miss, sc) in enumerate(practice(ims, np.random.default_rng(r), ims)):
            if (r, n) in rec or sc.sum() < 50: continue
            if time.time() - t > 60 * minutes: break
            gm, gs, _ = gp_auto(h["x"], miss)
            c, s = h["x"][~miss].mean(), h["x"][~miss].std()
            rec[r, n] = (h["id"], k, np.packbits(miss), np.packbits(sc), np.float32((gm - c) / s), np.float32(gs / s), c, s)
            if n % 50 == 0: print(r, n, f"{time.time() - t:.0f}s", flush=True)
    pickle.dump(rec, open(f, "wb")); rec = [rec[q] for q in sorted(rec)]
    np.savez(f"{OUT}/practice.npz", id=[r[0] for r in rec], kind=[r[1] for r in rec], miss=np.stack([r[2] for r in rec]), score=np.stack([r[3] for r in rec]),
             gm=np.stack([r[4] for r in rec]), gs=np.stack([r[5] for r in rec]), c=[r[6] for r in rec], s=[r[7] for r in rec])
    print("saved", len(rec), f"{time.time() - t:.0f}s")


class Practice:
    def __init__(s, images):
        z = np.load(f"{OUT}/practice.npz"); X = {i["id"]: i for i in images}
        un = lambda a: np.unpackbits(a, axis=1).reshape(-1, 256, 256).astype(bool)
        s.id, s.kind, s.c, s.s = z["id"], z["kind"], z["c"], z["s"]; s.miss, s.score, s.gm, s.gs = un(z["miss"]), un(z["score"]), z["gm"], z["gs"]
        s.x = np.stack([X[i]["x"] for i in s.id]); s.set = np.array([X[i]["dataset"] for i in s.id]); s.host = np.array([X[i]["kind"] for i in s.id])
        s.range = (np.nanmax(s.x, (1, 2)) - np.nanmin(s.x, (1, 2))) / s.s
        f = folds(images); s.fold = np.array([f[i] for i in s.id])
        s.z = np.float32(np.nan_to_num((s.x - s.c[:, None, None]) / s.s[:, None, None]))


def tensors(p, idx, flip=None):
    T = [torch.from_numpy(a[idx])[:, None].to(DEV) for a in (p.z, p.miss, p.gm, p.gs, p.score)]
    if flip is not None: T = [torch.where(flip[:, None, None, None], a.flip(3), a) for a in T]
    T[3] = T[3].clamp(min=1e-4)
    return T


def train(fold, minutes):
    ims = load(); p = Practice(ims); torch.manual_seed(fold); rng = np.random.default_rng(fold)
    tr, va = np.flatnonzero(p.fold != fold), np.flatnonzero(p.fold == fold)
    w = np.array([1 / ((p.set[tr] == p.set[i]) & (p.kind[tr] == p.kind[i])).sum() for i in tr]); w /= w.sum()   # sets and hole types count equally
    net = Net().to(DEV); opt = torch.optim.AdamW(net.parameters(), 6e-4, weight_decay=.05); ema = {k: v.clone() for k, v in net.state_dict().items()}
    t0 = time.time(); step = 0; run = []
    while (q := (time.time() - t0) / 60 / minutes) < 1:
        for g in opt.param_groups: g["lr"] = 6e-4 * min(1, step / 200) * (1 - q) + 1e-6
        idx = rng.choice(tr, 12, p=w); z, m, gm, gs, sc = tensors(p, idx, torch.rand(12, device=DEV) < .5)
        sg = torch.where(torch.rand(12, 1, 1, 1, device=DEV) < .5, -1., 1.)      # sign flip of the contrast
        with torch.autocast(DEV, dtype=torch.bfloat16): mu, sd = net(z * sg, m, gm * sg, gs)
        l = loss_fn(mu.float(), sd.float(), z * sg, sc, torch.tensor(p.range[idx], device=DEV, dtype=torch.float32))
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); step += 1; run.append(l.item())
        with torch.no_grad():
            for k, v in net.state_dict().items(): ema[k].lerp_(v, .005)
        if step % 500 == 0:   # only printed: training length is fixed beforehand, nothing is picked on the left-out fold
            print(f"fold {fold} step {step} train {np.mean(run[-500:]):.5f}", flush=True)
    net.load_state_dict(ema); torch.save(ema, f"{OUT}/net{fold}.pt")
    print(f"fold {fold} steps {step} done")


@torch.no_grad()
def apply(net, z, m, gm, gs):
    """Average over the left-right flip and the contrast sign."""
    out = []
    for f in (False, True):
        for s in (1, -1):
            g = (lambda a: a.flip(3)) if f else (lambda a: a)
            mu, sd = net(g(z) * s, g(m), g(gm) * s, g(gs)); out.append((g(mu) * s, g(sd)))
    return torch.stack([o[0] for o in out]).mean(0), torch.stack([o[1] for o in out]).mean(0)


if __name__ == "__main__":
    prepare(float(sys.argv[2])) if sys.argv[1] == "prepare" else train(int(sys.argv[2]), float(sys.argv[3]))
