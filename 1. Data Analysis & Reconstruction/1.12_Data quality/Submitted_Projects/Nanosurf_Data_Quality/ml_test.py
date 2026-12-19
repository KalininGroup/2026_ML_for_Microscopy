"""Would machine learning be better than our fixed limits? Writes results/ml_test.json.
  python ml_test.py data <folder with the .jpk files> <cache.npz>   makes training and test scans, and tests Q with other limits
  python ml_test.py learn <cache.npz>                               trains two models on simulated scans and compares them with Q (needs torch, scikit-learn)
Models: "Forest" gets the same measurements as Q and learns the limits. "Neural net" gets only the pixels of both passes.
Both learn the true quality of 2650 simulated scans. Test scans use other seeds; the 31 scans from another lab are never used for training."""
import sys, os, glob, json, multiprocessing as mp, numpy as np
MODE, ARG = sys.argv[1:2], sys.argv[2:]
if MODE == ["data"]: sys.argv[1:] = ["6000000"]
KEYS = ["SCAR", "TONE", "COPY", "FLOOR", "ROWS"]; BASE = [1.7, 2.5, .995, -38., .2]; NEWLAB = 31 * 7

def settings():
    """Our limits, each limit moved alone (about 20%), and 40 random mixtures in the same range."""
    lo, hi = [1.36, 2., .99, -46., .1], [2.04, 3., .9975, -30., .3]; S = [list(BASE)]; r = np.random.default_rng(0)
    for i in range(5): S += [BASE[:i] + [v[i]] + BASE[i + 1:] for v in (lo, hi)]
    return S + [list(r.uniform(lo, hi)) for _ in range(40)]

def describe(a, b, size, limits=False):
    """Pixels for the network, plain measurements for the forest, Q, and Q under other limits."""
    import afmq; from scipy.ndimage import median_filter
    r = afmq.score(a, b, size); A, B = afmq.flatten(a), afmq.flatten(b); m = (A + B) / 2; P = (np.abs(np.fft.rfft(m * np.hanning(m.shape[1]), axis=1)) ** 2).mean(0)[5:-3]; peak = P / (np.exp(median_filter(np.log(P + 1e-30), 15)) + 1e-30)
    d = np.sqrt(np.minimum(((m[1:-1] - m[:-2]) ** 2).mean(1), ((m[1:-1] - m[2:]) ** 2).mean(1))); d = d / (np.quantile(d, .1) + 1e-12); cc = [np.corrcoef(m[i], m[i + 1])[0, 1] for i in range(len(m) - 1)]
    x = [r["corr"], r["real"], np.log(peak.max()), np.log(d.max()), np.log(np.quantile(d, .95)), np.median(cc), np.max(cc), r["ring"], max(r["noise_floor"], -120), r["line_noise_corr"]]; B = np.roll(B, int(np.argmax([np.corrcoef(np.roll(B, l, 1)[:, 12:-12].ravel(), A[:, 12:-12].ravel())[0, 1] for l in range(-10, 11)])) - 10, 1)
    px = np.stack([A, B])[:, :512, :512] / (A.std() + 1e-12); q = [r["Q"]]
    if limits:
        s, q = afmq.spectra(A, B * 0 + afmq.flatten(b), size), []
        for L in settings():
            [setattr(afmq, k, v) for k, v in zip(KEYS, L)]; c = np.prod([1 - v for v in afmq.artifacts(A, afmq.flatten(b), s).values()]) if r["clean"] > 0 else 0
            q.append(np.sqrt(r["corr"] * r["real"]) * c / (1 + np.exp(-(r["noise_floor"] - afmq.FLOOR))) / (1 + np.exp((r["line_noise_corr"] - afmq.ROWS) / .02)))
        [setattr(afmq, k, v) for k, v in zip(KEYS, BASE)]; assert abs(q[0] - r["Q"]) < 1e-9
    return px.astype("f2"), np.array(x, "f4"), np.array(q, "f4")

def crop(p, r): y, x = (r.integers(0, n - 256 + 1) for n in p.shape[1:]); return p[:, y:y + 256, x:x + 256]
def train_random(i):
    import validate as va, twin
    f, b, z, _ = va.make(10_000 + i); p, x, _ = describe(f, b, 1000); return crop(p, np.random.default_rng(i)), x, twin.truth(f, z)["detail"]
def train_edits(i):
    import validate as va, twin
    s = va.SEED0 + 20_000 + i; r = np.random.default_rng(s); z = twin.surface(s, rq=r.uniform(.2, .4), corr=r.uniform(5, 10)); f, b = twin.scan(z, R=r.uniform(4, 15), blur=r.uniform(6, 25), noise=10 ** r.uniform(-2, -.7), pink=10 ** r.uniform(-2, -1), seed=s, hyst=0); o = []
    for k, v in va.tricks(f, b).items():
        for F, B in v: p, x, _ = describe(F, B, 1000); o.append((crop(p, r), x, twin.truth(F, z)["detail"]))
    return o
def test_random(i):
    import validate as va, twin
    f, b, z, info = va.make(i); return (*describe(f, b, 1000, True), twin.truth(f, z)["detail"], bool(info["art"]))
def test_edits(i):
    import validate as va, twin
    s = va.SEED0 + 2000 + i; z = twin.surface(s); f, b = twin.scan(z, blur=11, noise=.06, pink=.05, seed=s, hyst=0); return [(*describe(F, B, 1000, True), twin.truth(F, z)["detail"], i) for F, B in [(f, b)] + [p for v in va.tricks(f, b).values() for p in v]]
def test_blunt(a): import cluster_real as cr; f, b, _ = cr.fault(a[0], a[1], 3); return (*describe(f, b, 1000, True), 0., a[0])
def test_lab(f):
    import other_labs as ol; a, b, size = ol.read_jpk(f); return [(*describe(F, B, size, True), 0., 0) for F, B in [(a, b)] + list(ol.damage(a, b).values())]

def data(jpk, out):
    D = {}
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", 7))) as p:
        for n, L in (("random", p.map(test_random, range(300), 5)), ("edits", sum(p.map(test_edits, range(8), 1), [])), ("blunt", p.map(test_blunt, [(i, k) for i in range(40) for k in (0, 1)], 4)), ("lab", sum(p.map(test_lab, sorted(glob.glob(jpk + "/*.jpk")), 1), []))):
            print(n, len(L), flush=True); D.update({n + "_x": np.stack([r[1] for r in L]), n + "_q": np.stack([r[2] for r in L]), n + "_t": np.array([r[3] for r in L]), n + "_i": np.array([r[4] for r in L])}); P = np.empty(len(L), object); P[:] = [r[0] for r in L]; D[n + "_p"] = P
        T = p.map(train_random, range(1200), 10) + sum(p.map(train_edits, range(50), 1), []); print("train", len(T), flush=True)
    D.update(train_p=np.stack([r[0] for r in T]), train_x=np.stack([r[1] for r in T]), train_t=np.array([r[2] for r in T])); np.savez(out, **D)

def grade(D, P):
    """The same tests for any score. P holds its values on the four test sets."""
    from scipy.stats import spearmanr
    import cluster_real as cr
    nm = np.array(cr.NM); r, e, b, l = P["random"], P["edits"], np.asarray(P["blunt"]).reshape(40, 2), np.asarray(P["lab"]).reshape(-1, 7); fool = lambda new, old: new >= old - .02 * abs(old); t, i = D["edits_t"], D["edits_i"]; first = {k: np.where(i == k)[0][0] for k in set(i)}
    j = [k for k in range(len(t)) if k != first[i[k]] and t[k] < t[first[i[k]]] - .05]; sd = np.sqrt(np.mean([b[nm == q, 0].var(ddof=1) for q in set(nm)])); c = D["random_i"] == 0
    return dict(rank=float(spearmanr(r, D["random_t"])[0]), rank_clean=float(spearmanr(r[c], D["random_t"][c])[0]), fooled=int(sum(fool(e[k], e[first[i[k]]]) for k in j)), edits=len(j), blunt=int((b[:, 1] < b[:, 0] - 2 * sd).sum()), lab=int(fool(l[:, 1:], l[:, :1]).sum()), lab_by=fool(l[:, 1:], l[:, :1]).sum(0).tolist(), lab_n=int(l[:, 1:].size))

def learn(path):
    import torch, torch.nn as nn; from sklearn.ensemble import RandomForestRegressor
    D = np.load(path, allow_pickle=True); N = ("random", "edits", "blunt", "lab"); out = dict(limits=[], learned={}, settings=settings(), keys=KEYS, train=len(D["train_t"]))
    for k in range(len(settings())): out["limits"].append(grade(D, {n: D[n + "_q"][:, k].astype(float) for n in N}))
    L = out["limits"]; print("Q with our limits", L[0]); [print("%-44s" % np.round(s, 3), {k: round(v, 3) for k, v in g.items() if k in ("rank", "fooled", "blunt", "lab")}) for s, g in zip(settings()[1:11], L[1:11])]; print("40 random mixtures: ", {k: (round(min(g[k] for g in L[11:]), 3), round(max(g[k] for g in L[11:]), 3)) for k in ("rank", "fooled", "blunt", "lab")})
    y = D["train_t"].astype("f4"); out["learned"]["Forest"] = [grade(D, {n: (lambda m: m.predict(D[n + "_x"]))(M) for n in N}) for M in [RandomForestRegressor(500, min_samples_leaf=3, n_jobs=-1, random_state=s).fit(D["train_x"], y) for s in range(3)]]; print("Forest", out["learned"]["Forest"], flush=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"; X = torch.tensor(D["train_p"].astype("f4")); Y = torch.tensor(y)
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); c = [3, 16, 32, 64, 96, 128]; s.f = nn.Sequential(*[m for i in range(5) for m in (nn.Conv2d(c[i], c[i + 1], 3, padding=1, bias=False), nn.BatchNorm2d(c[i + 1]), nn.ReLU(), nn.Conv2d(c[i + 1], c[i + 1], 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c[i + 1]), nn.ReLU())]); s.h = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))
        def forward(s, x): q = s.f(torch.cat([x, x[:, :1] - x[:, 1:]], 1).clamp(-8, 8)).flatten(2); return torch.sigmoid(s.h(torch.cat([q.mean(2), q.amax(2)], 1)))[:, 0]
    out["learned"]["Neural net"] = []
    for seed in range(3):
        torch.manual_seed(seed); r = np.random.default_rng(seed); net = Net().to(dev); E = 30; o = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); B = 32; sch = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, total_steps=E * (len(Y) // B)); net.train()
        for ep in range(E):
            p, tot = r.permutation(len(Y)), 0
            for k in range(len(Y) // B):
                i = p[k * B:(k + 1) * B]; u, v = r.integers(0, 97, 2); x, t = X[i][:, :, u:u + 160, v:v + 160], Y[i].to(dev)
                if r.random() < .5: x = x.flip(2)
                if r.random() < .5: x = x.flip(3)
                if r.random() < .5: x = -x
                l = nn.functional.mse_loss(net(x.to(dev)), t); o.zero_grad(); l.backward(); o.step(); sch.step(); tot += l.item()
            if ep % 5 == 4: print("net", seed, "epoch", ep + 1, "error", round((tot / (len(Y) // B)) ** .5, 3), flush=True)
        net.eval()
        def see(p):
            p = np.asarray(p, "f4"); g = [0, (p.shape[1] - 160) // 2, p.shape[1] - 160]; c = [p[:, y:y + 160, x:x + 160] for y in g for x in g]
            with torch.no_grad(): return float(net(torch.tensor(np.stack(c)).to(dev)).mean())
        out["learned"]["Neural net"].append(grade(D, {n: np.array([see(p) for p in D[n + "_p"]]) for n in N})); print("Neural net", out["learned"]["Neural net"][-1], flush=True)
        json.dump(out, open("results/ml_test.json", "w"), indent=1)

if __name__ == "__main__": data(*ARG) if MODE == ["data"] else learn(*ARG)
