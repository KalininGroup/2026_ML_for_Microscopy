"""Same code as the Colab notebook, as one script. Needs numpy and matplotlib. Results go to ./results"""

# %% ----------------------------------------------------------------
#@title 1. Settings
SEEDS = [0, 1]     # more seeds = smaller error bars; each seed takes ~5-8 min on free Colab
SWEEPS = 150       # how long each simulated world relaxes

import os, json, time, shutil
from itertools import product
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

os.makedirs("results", exist_ok=True)

# %% ----------------------------------------------------------------
#@title 2. Core code (simulator, images, descriptors)  - run once
N, PITCH, FRACTION = 30, 8, .45                    # 30x30 atoms, 8 pixels per atom, 45 % bright
TOUCH  = [(1, 0), (-1, 0), (0, 1), (0, -1)]        # touching neighbours
DIAG   = [(1, 1), (1, -1), (-1, 1), (-1, -1)]      # diagonal pairs      (range 1, INSIDE the 12-bin cross)
KNIGHT = [(2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2)]   # range 2 (OUTSIDE)
FAR3   = [(3, 1), (3, -1), (-3, 1), (-3, -1), (1, 3), (1, -3), (-1, 3), (-1, -3)]   # range 3 (further out)


def half_offsets(R):
    # offsets in a (2R+1)x(2R+1) window, one of each +/- pair (opposite offsets give the same average)
    return [(y, x) for y in range(-R, R + 1) for x in range(-R, R + 1) if (y, x) > (0, 0)]


# ---- simulator: works for interactions of ANY range -------------------------------------
# Energy/kT = sum over bond classes of (strength x number of unlike pairs). Atoms swap places (fixed composition).
def neighbour_table(offsets):
    sites = np.arange(N * N).reshape(N, N)
    return np.stack([np.roll(sites, (-dy, -dx), (0, 1)).ravel() for dy, dx in offsets], 1)


def local_energy(s, row, site, nbr, w):
    return (w * (s[row[:, None], nbr[site]] != s[row, site][:, None])).sum(1)


def simulate(w_touch, w_far, far, rng, sweeps=150, every=25):
    # many independent small worlds evolve together; each step proposes one random swap per world
    worlds, size = len(w_touch), N * N
    s = np.ones((worlds, size), np.int8)
    s[:, round(FRACTION * size):] = -1
    s = rng.permuted(s, axis=1)
    nbr = neighbour_table(TOUCH + far)
    w = np.concatenate([np.repeat(w_touch[:, None], 4, 1), np.repeat(w_far[:, None], len(far), 1)], 1)
    row, trace = np.arange(worlds), []
    for step in range(sweeps * size):
        i, j = rng.integers(0, size, worlds), rng.integers(0, size, worlds)
        si, sj = s[row, i].copy(), s[row, j].copy()
        before = local_energy(s, row, i, nbr, w) + local_energy(s, row, j, nbr, w)
        s[row, i], s[row, j] = sj, si
        d_energy = local_energy(s, row, i, nbr, w) + local_energy(s, row, j, nbr, w) - before
        undo = ~(rng.random(worlds) < np.exp(-d_energy))
        s[row[undo], i[undo]], s[row[undo], j[undo]] = si[undo], sj[undo]
        if (step + 1) % (every * size) == 0:          # equilibration trace: fraction of unlike touching bonds
            g = s.reshape(worlds, N, N)
            trace.append(((g != np.roll(g, 1, 1)).mean((1, 2)) + (g != np.roll(g, 1, 2)).mean((1, 2))) / 2)
    return s.reshape(worlds, N, N), np.array(trace)


def self_test(rng):
    # brute-force check: fast local energy change == change of the TOTAL energy (incl. swaps of interacting atoms)
    offsets = TOUCH + KNIGHT + DIAG + FAR3
    worlds, nbr = 6, neighbour_table(offsets)
    cw = rng.uniform(-.5, .5, (worlds, 4))             # one strength per bond class
    w = np.concatenate([np.repeat(cw[:, :1], 4, 1), np.repeat(cw[:, 1:2], 8, 1),
                        np.repeat(cw[:, 2:3], 4, 1), np.repeat(cw[:, 3:], 8, 1)], 1)
    s = rng.choice(np.array([-1, 1], np.int8), (worlds, N * N))
    row = np.arange(worlds)

    def total(spins):
        g = spins.reshape(worlds, N, N)
        return sum(w[:, k] * (g != np.roll(g, (-dy, -dx), (1, 2))).sum((1, 2))
                   for k, (dy, dx) in enumerate(offsets)) / 2

    for dy, dx in [(0, 1), (2, 1), (1, 1), (3, 1), (0, 0), (7, 5)]:
        i = rng.integers(0, N * N, worlds)
        j = ((i // N + dy) % N) * N + (i % N + dx) % N
        loc0, tot0 = local_energy(s, row, i, nbr, w) + local_energy(s, row, j, nbr, w), total(s)
        si, sj = s[row, i].copy(), s[row, j].copy()
        s[row, i], s[row, j] = sj, si
        d_loc = local_energy(s, row, i, nbr, w) + local_energy(s, row, j, nbr, w) - loc0
        np.testing.assert_allclose(d_loc, total(s) - tot0, atol=1e-9)
    print("self-test passed: fast energy change == brute-force total energy change")


# ----  STM-like picture -> one number per atom ------------------------
def render(s, rng, noise):
    p = PITCH
    amp = np.where(s > 0, 1.25, .70) * rng.normal(1., .04, s.shape)
    r = np.arange(N * p)
    dist = (r[:, None] - (r[::p] + p // 2) + len(r) // 2) % len(r) - len(r) // 2
    kernel = np.exp(-.5 * (dist / 1.25) ** 2) * (np.abs(dist) <= p)
    image = kernel @ amp @ kernel.T
    phase = 2 * np.pi * r / len(r)
    image += .12 * (np.sin(1.1 * phase) + .7 * np.cos(.8 * phase[:, None]))
    image += rng.normal(0., noise, image.shape)
    image -= image.min((1, 2), keepdims=True)
    return image / image.max((1, 2), keepdims=True)


def tiles(images):
    p = PITCH
    t = images.reshape(-1, N, p, N, p).transpose(0, 1, 3, 2, 4)
    return t - t.mean((3, 4), keepdims=True)


def project(t, template):
    z = np.einsum('bijuv,uv->bij', t, template)
    z -= z.mean((1, 2), keepdims=True)
    z /= z.std((1, 2), keepdims=True)
    return z


def images_to_z(spins, noise, seed, copies, n_fit):
    # render every world, learn the 'mean spot' from the first n_fit copies, then reduce all images to atom amplitudes
    rr = np.random.default_rng(seed ^ 100)
    batches = (tiles(render(b, rr, noise)) for b in np.split(spins, copies))
    train = np.concatenate([next(batches) for _ in range(n_fit)])
    template = train.mean((0, 1, 2))
    return np.concatenate([project(train, template)] + [project(t, template) for t in batches])


# ---- descriptors ----------------------------------------------------------------------------------
def physics_hist(s):
    # the challenge's 12-bin codebook: centre atom + 4 arms, rotations/mirrors merged
    ring = np.stack([np.roll(s, d, (1, 2)) for d in [(1, 0), (0, -1), (-1, 0), (0, 1)]], axis=-1)
    count = (ring > 0).sum(-1)
    changes = (ring != np.roll(ring, 1, axis=-1)).sum(-1)
    codes = 6 * (s > 0) + count + (count > 2) + (changes == 4)
    return np.stack([(codes == k).mean((1, 2)) for k in range(12)], axis=1)


def correlations(z, offsets):
    # 'do two atoms at this offset look alike?' averaged over the image
    return np.stack([(z * np.roll(z, o, (1, 2))).mean((1, 2)) for o in offsets], 1)


def conditional_weights(z, R=2, ridge=.01):
    # the guessing game: predict each atom from its neighbours in a (2R+1)x(2R+1) window (ridge regression)
    offs = np.array(half_offsets(R))
    both = np.vstack([offs, -offs])
    diffs = both[:, None, :] - both[None, :, :]
    cov = np.fft.ifft2(abs(np.fft.fft2(z)) ** 2).real / N ** 2
    rhs = cov[:, both[:, 0], both[:, 1]]
    gram = cov[:, diffs[:, :, 0], diffs[:, :, 1]]
    w = np.linalg.solve(gram + ridge * np.eye(len(both)), rhs[..., None])[..., 0]
    return w.reshape(len(z), 2, -1).mean(1)


def fit_directions(z, rng, R=2):
    # keep only directions that stand out above a shuffled-image noise floor (no labels used)
    centered = lambda m: m - m.mean(0)
    null = []
    for _ in range(50):
        sh = rng.permuted(z.reshape(len(z), -1), axis=1).reshape(z.shape)
        null.append(np.linalg.svd(centered(conditional_weights(sh, R)), compute_uv=False)[0])
    cutoff = 1.25 * np.quantile(null, .95)
    _, sv, vt = np.linalg.svd(centered(conditional_weights(z, R)), full_matrices=False)
    return vt[:int((sv > cutoff).sum())].T


# ---- scoring ---------------------------------------------------------------------------------------
def score(feat, grid, n_ref, n_test, hist=False):
    # nearest reference setting (Euclidean; square root for histograms, as in the pilot)
    f = feat.reshape(-1, len(grid), feat.shape[-1])
    lib, tests = f[-n_test - n_ref:-n_test].mean(0), f[-n_test:].reshape(-1, f.shape[-1])
    if hist:
        lib, tests = np.sqrt(lib), np.sqrt(tests)
    guess = grid[np.linalg.norm(tests[:, None] - lib, axis=2).argmin(1)]
    truth = np.tile(grid, (n_test, 1))
    return {"both": (guess == truth).all(1).mean(), "hidden": (guess[:, 1] == truth[:, 1]).mean()}


def detect_curve(feat, T, n_ref, n_test, hist=False):
    # two-way test: is an unknown image closer to the reference at strength t, or to the reference at 0?
    f = feat.reshape(-1, len(T), feat.shape[-1])
    ref, tst = f[-n_test - n_ref:-n_test], f[-n_test:]
    if hist:
        ref, tst = np.sqrt(ref), np.sqrt(tst)
    k0, ts, acc = int(np.flatnonzero(T == 0)[0]), [], []
    for k, t in enumerate(T):
        if t <= 0:
            continue
        hits = []
        for kk in (k, int(np.flatnonzero(T == -t)[0])):          # pool +t and -t
            a, b = ref[:, kk].mean(0), ref[:, k0].mean(0)
            for x, is_hidden in ((tst[:, kk], True), (tst[:, k0], False)):
                hits.append(((np.linalg.norm(x - a, axis=1) < np.linalg.norm(x - b, axis=1)) == is_hidden).mean())
        ts.append(float(t)); acc.append(float(np.mean(hits)))
    return {"T": ts, "acc": acc}


# ---- the challenge notebook's own baseline, in frozen form: k-means codebook of 3x3-atom image windows ----
def windows_one(image, k):
    # every k x k atom window of ONE image (periodic), as normalised vectors: (N*N, k*k*PITCH*PITCH)
    p, r = PITCH, k // 2
    t = image.reshape(N, p, N, p).transpose(0, 2, 1, 3)
    rows = [np.concatenate([np.roll(t, (-dy, -dx), (0, 1)) for dx in range(-r, r + 1)], axis=3) for dy in range(-r, r + 1)]
    win = np.concatenate(rows, axis=2).reshape(N * N, -1).astype(np.float32)
    win -= win.mean(1, keepdims=True)
    return win / (win.std(1, keepdims=True) + 1e-6)


def kmeans_hist_descriptor(images, train_idx, k_atoms, n_codewords=12, seed=0, per_image=40):
    # learn the codewords once from unlabeled training images, freeze them, describe every image by its codeword histogram
    rng = np.random.default_rng(seed)
    pool = np.concatenate([windows_one(images[i], k_atoms)[rng.choice(N * N, per_image, replace=False)] for i in train_idx])
    sc = StandardScaler().fit(pool)
    km = KMeans(n_clusters=n_codewords, n_init=5, random_state=seed).fit(sc.transform(pool))
    hist = np.zeros((len(images), n_codewords))
    for i in range(len(images)):
        lab = km.predict(sc.transform(windows_one(images[i], k_atoms)))
        hist[i] = np.bincount(lab, minlength=n_codewords) / len(lab)
    return hist


# ---- continuous parameter estimation (ridge regression), used to test unseen couplings ----
def ridge_fit_predict(Xtr, ytr, Xte, groups, alphas=(1e-3, 1e-2, .1, 1, 10, 100)):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B, ym = (Xtr - mu) / sd, (Xte - mu) / sd, ytr.mean(0)
    solve = lambda a, X, y: np.linalg.solve(X.T @ X + a * np.eye(X.shape[1]), X.T @ (y - ym))
    errs = []
    for a in alphas:                                   # choose the penalty by leave-one-group-out
        e = 0.
        for g in np.unique(groups):
            tr, va = groups != g, groups == g
            e += ((A[va] @ solve(a, A[tr], ytr[tr]) + ym - ytr[va]) ** 2).sum()
        errs.append(e)
    return B @ solve(alphas[int(np.argmin(errs))], A, ytr) + ym


def r2(y, p):
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


self_test(np.random.default_rng(0))

# %% ----------------------------------------------------------------
#@title 3. Run experiment 1
T_GRID = np.array([-1, -.75, -.5, -.25, 0, .25, .5, .75, 1.])
FAMILIES_A = {"INSIDE the 12-bin cross (diagonal pair, offset 1,1)": (DIAG, 4),
              "OUTSIDE the 12-bin cross (knight's move, offset 2,1)": (KNIGHT, 8)}
NOISES = [.12, .30]                       # image noise levels
N_FIT, N_REF, N_TEST_A = 6, 6, 16         # unlabeled fitting copies, reference copies, test copies


def run_A(seed):
    path = f"results/A_seed{seed}.json"
    if os.path.exists(path):
        print(f"seed {seed}: loaded saved results"); return
    out, copies, t0 = {}, N_FIT + N_REF + N_TEST_A, time.time()
    for fam, (far, nb) in FAMILIES_A.items():
        rng = np.random.default_rng(1000 + seed)
        hidden = np.tile(T_GRID / nb, copies)
        spins, trace = simulate(np.full(len(hidden), .25), hidden, far, rng, SWEEPS)
        top = hidden == hidden.max()
        print(f"  seed {seed} [{fam[:7]}] unlike-bond fraction (strongest world) sweep {25*(len(trace)//2)} -> "
              f"{25*len(trace)}: {trace[len(trace)//2 - 1, top].mean():.4f} -> {trace[-1, top].mean():.4f}   ({time.time()-t0:.0f}s)")
        for noise in NOISES:
            z = images_to_z(spins, noise, 1000 + seed, copies, N_FIT)
            corr = correlations(z, half_offsets(2))
            L = fit_directions(z[:N_FIT * len(T_GRID)], np.random.default_rng(10))
            feats = {"12 bins (image)": (physics_hist(np.where(z > 0, 1, -1)), True),
                     "window correlations": (corr, False)}
            if L.shape[1]:
                feats["learned directions"] = (corr @ L, False)
            for name, (f, is_hist) in feats.items():
                out[f"{fam}|{noise}|{name}"] = detect_curve(f, T_GRID, N_REF, N_TEST_A, is_hist)
    json.dump(out, open(path, "w"))


for seed in SEEDS:
    run_A(seed)
print("experiment 1 done")

# %% ----------------------------------------------------------------
#@title 4. Plot experiment 1
A = [json.load(open(f"results/A_seed{s}.json")) for s in SEEDS]
fams, descs = list(FAMILIES_A), ["12 bins (image)", "window correlations", "learned directions"]
colour = {"12 bins (image)": "#777777", "window correlations": "#4C72B0", "learned directions": "#C44E52"}


def crossing(ts, acc, level=.8):
    for k in range(len(ts)):
        if acc[k] >= level:
            if k == 0:
                return ts[0]
            return ts[k - 1] + (level - acc[k - 1]) * (ts[k] - ts[k - 1]) / (acc[k] - acc[k - 1])
    return None


fig, axes = plt.subplots(len(NOISES), 2, figsize=(11, 7.5), sharey=True)
rows = []
for r, noise in enumerate(NOISES):
    for c, fam in enumerate(fams):
        ax = axes[r, c]
        for d in descs:
            runs = [a[f"{fam}|{noise}|{d}"] for a in A if f"{fam}|{noise}|{d}" in a]
            if not runs:
                continue
            ts, acc = np.array(runs[0]["T"]), np.array([x["acc"] for x in runs]) * 100
            ax.errorbar(ts, acc.mean(0), yerr=acc.std(0) if len(runs) > 1 else None, marker="o", ms=4,
                        color=colour[d], label=d, capsize=2)
            cross = crossing(ts, acc.mean(0) / 100)
            rows.append((fam.split(" (")[0], noise, d, cross))
        ax.axhline(50, color="k", ls=":", lw=1); ax.axhline(80, color="gray", ls="--", lw=.8)
        ax.set_title(f"{fam.split(' (')[0]}, image noise {noise}", fontsize=9)
        ax.set_xlabel("total hidden strength"); ax.set_ylim(40, 102)
        if c == 0:
            ax.set_ylabel("correct (%)   dotted = chance, dashed = 80%")
axes[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("Experiment 1: how weak a hidden interaction can each descriptor detect?", fontsize=11)
fig.tight_layout(); fig.savefig("results/fig_1_sensitivity.png", dpi=160); plt.show()

print("Weakest total hidden strength detected at 80% accuracy (lower = more sensitive; '-' = never reached):")
for fam, noise, d, cr in rows:
    print(f"  {fam:32s} noise {noise:<5} {d:22s} {'-' if cr is None else f'{cr:.2f}'}")

# %% ----------------------------------------------------------------
#@title 5. Run experiments 2 and 3 (they share the same simulations)
RANGES = {1: ("range 1: diagonal (1,1)", DIAG, 4), 2: ("range 2: knight (2,1)", KNIGHT, 8),
          3: ("range 3: jump (3,1)", FAR3, 8)}
N_TEST_B = 10


def run_BC(seed):
    path = f"results/BC_seed{seed}.json"
    if os.path.exists(path):
        print(f"seed {seed}: loaded saved results"); return
    out, copies, t0, zs = {}, N_FIT + N_REF + N_TEST_B, time.time(), {}
    for r, (label, far, nb) in RANGES.items():
        s_h = .8 / nb                                         # total hidden strength 0.8 in every world
        grid = np.array(list(product([.10, .25, .40], [-s_h, 0., s_h])))
        rng = np.random.default_rng(2000 + seed)
        w1, wh = np.tile(grid[:, 0], copies), np.tile(grid[:, 1], copies)
        spins, trace = simulate(w1, wh, far, rng, SWEEPS)
        top = (w1 == .40) & (wh == wh.max())
        print(f"  seed {seed} [{label}] unlike-bond fraction (strongest world) sweep {25*(len(trace)//2)} -> "
              f"{25*len(trace)}: {trace[len(trace)//2 - 1, top].mean():.4f} -> {trace[-1, top].mean():.4f}   ({time.time()-t0:.0f}s)")
        for noise in NOISES:
            z = images_to_z(spins, noise, 2000 + seed, copies, N_FIT)
            zs[(r, noise)] = (grid, z)
            for R in (1, 2, 3):                               # window of (2R+1)x(2R+1) atoms
                out[f"B|{r}|{noise}|R{R}"] = float(score(correlations(z, half_offsets(R)), grid, N_REF, N_TEST_B)["hidden"])
            out[f"B|{r}|{noise}|12 bins"] = float(score(physics_hist(np.where(z > 0, 1, -1)), grid, N_REF, N_TEST_B, True)["hidden"])
            if noise == .12:                                      # experiment 4: the challenge's own kind of baseline
                rr = np.random.default_rng((2000 + seed) ^ 100)
                imgs = np.concatenate([render(b, rr, noise) for b in np.split(spins, copies)])
                for K in (12, 100):
                    h = kmeans_hist_descriptor(imgs, np.arange(N_FIT * len(grid)), 3, K)
                    out[f"D|{r}|{noise}|k-means K={K}"] = float(score(h, grid, N_REF, N_TEST_B, True)["hidden"])
                out[f"D|{r}|{noise}|12 bins"] = out[f"B|{r}|{noise}|12 bins"]
                out[f"D|{r}|{noise}|R2"] = out[f"B|{r}|{noise}|R2"]
                out[f"D|{r}|{noise}|cond. weights"] = float(score(conditional_weights(z, 2), grid, N_REF, N_TEST_B)["hidden"])
    # experiment 3: frozen vs refit (ranges 1 and 2 are the two worlds)
    for noise in NOISES:
        L = {r: fit_directions(zs[(r, noise)][1][:N_FIT * 9], np.random.default_rng(10)) for r in (1, 2)}
        for target in (1, 2):
            other, (grid, z) = 3 - target, zs[(target, noise)]
            corr = correlations(z, half_offsets(2))
            res = {"12 bins": score(physics_hist(np.where(z > 0, 1, -1)), grid, N_REF, N_TEST_B, True)["hidden"],
                   "window correlations": score(corr, grid, N_REF, N_TEST_B)["hidden"]}
            if L[other].shape[1]:
                res["frozen (fitted on the other world)"] = score(corr @ L[other], grid, N_REF, N_TEST_B)["hidden"]
            if L[target].shape[1]:
                res["refit on own images (no labels)"] = score(corr @ L[target], grid, N_REF, N_TEST_B)["hidden"]
            for k, v in res.items():
                out[f"C|{target}|{noise}|{k}"] = float(v)
    json.dump(out, open(path, "w"))


for seed in SEEDS:
    run_BC(seed)
print("experiments 2 and 3 done")

# %% ----------------------------------------------------------------
#@title 6. Plot experiment 2
BC = [json.load(open(f"results/BC_seed{s}.json")) for s in SEEDS]


def agg(key):
    v = np.array([b[key] for b in BC if key in b]) * 100
    return (v.mean(), v.std() if len(v) > 1 else 0.) if len(v) else (np.nan, 0.)


cats = ["12 bins", "R1", "R2", "R3"]
labels = ["12 bins", "reach 1", "reach 2", "reach 3"]
fig, axes = plt.subplots(1, len(NOISES), figsize=(11, 4.2), sharey=True)
for ax, noise in zip(axes, NOISES):
    for r, (label, _, _) in RANGES.items():
        m, s = zip(*[agg(f"B|{r}|{noise}|{c}") for c in cats])
        ax.errorbar(range(4), m, yerr=s, marker="o", capsize=3, label=label)
    ax.axhline(100 / 3, color="k", ls=":", lw=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_title(f"image noise {noise}", fontsize=9); ax.set_ylim(0, 105)
axes[0].set_ylabel("hidden strength identified (%)   dotted = chance")
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Experiment 2: a descriptor must reach as far as the interaction", fontsize=11)
fig.tight_layout(); fig.savefig("results/fig_2_window_reach.png", dpi=160); plt.show()

print("Accuracy (%) by interaction range (rows) and descriptor (columns), noise 0.12:")
print(f"  {'':26s}" + "".join(f"{l:>14s}" for l in labels))
for r, (label, _, _) in RANGES.items():
    print(f"  {label:26s}" + "".join(f"{agg(f'B|{r}|0.12|{c}')[0]:14.0f}" for c in cats))

# %% ----------------------------------------------------------------
#@title 7. Plot experiment 3
methods = ["12 bins", "window correlations", "frozen (fitted on the other world)", "refit on own images (no labels)"]
colours = ["#999999", "#4C72B0", "#DD8452", "#C44E52"]
fig, axes = plt.subplots(1, len(NOISES), figsize=(11, 4.2), sharey=True)
for ax, noise in zip(axes, NOISES):
    for k, (m_name, col) in enumerate(zip(methods, colours)):
        vals = [agg(f"C|{target}|{noise}|{m_name}") for target in (1, 2)]
        ax.bar(np.arange(2) + (k - 1.5) * .2, [v[0] for v in vals], .2, yerr=[v[1] for v in vals],
               color=col, capsize=3, label=m_name)
    ax.axhline(100 / 3, color="k", ls=":", lw=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["new world: hidden pair\nINSIDE the cross", "new world: hidden pair\nOUTSIDE the cross"], fontsize=8)
    ax.set_title(f"image noise {noise}", fontsize=9); ax.set_ylim(0, 105)
axes[0].set_ylabel("hidden strength identified (%)   dotted = chance")
axes[0].legend(fontsize=7, loc="lower left")
fig.suptitle("Experiment 3: frozen descriptor vs refit without labels", fontsize=11)
fig.tight_layout(); fig.savefig("results/fig_3_frozen_vs_refit.png", dpi=160); plt.show()

print("Accuracy (%), noise 0.12:")
for target, name in ((1, "inside"), (2, "outside")):
    print(f"  new world {name:8s}" + "".join(f"  {m[:22]}: {agg(f'C|{target}|0.12|{m}')[0]:.0f}" for m in methods))

# %% ----------------------------------------------------------------
#@title 9. Plot experiment 4
cats4 = [("12 bins", "12-bin physics codebook"), ("k-means K=12", "k-means window codebook, 12 codewords (notebook style)"),
         ("k-means K=100", "k-means window codebook, 100 codewords"), ("R2", "ours: pair correlations, reach 2")]
fig, ax = plt.subplots(figsize=(9, 4.2))
for k, (key, label) in enumerate(cats4):
    vals = [agg(f"D|{r}|0.12|{key}") for r in (1, 2, 3)]
    ax.bar(np.arange(3) + (k - 1.5) * .2, [v[0] for v in vals], .2, yerr=[v[1] for v in vals], capsize=3, label=label)
ax.axhline(100 / 3, color="k", ls=":", lw=1)
ax.set_xticks(range(3)); ax.set_xticklabels([RANGES[r][0] for r in (1, 2, 3)], fontsize=9)
ax.set_ylim(0, 112); ax.set_ylabel("hidden strength identified (%)   dotted = chance")
ax.legend(fontsize=7, loc="upper right", ncol=2)
ax.set_title("Experiment 4: against the challenge's own baselines (image noise 0.12)", fontsize=10)
fig.tight_layout(); fig.savefig("results/fig_4_baselines.png", dpi=160); plt.show()
print("Accuracy (%), noise 0.12:")
for r in (1, 2, 3):
    print(f"  {RANGES[r][0]:26s}" + "".join(f"  {lab[:26]}: {agg(f'D|{r}|0.12|{key}')[0]:.0f}" for key, lab in cats4))

# %% ----------------------------------------------------------------
#@title 10. Run and plot experiment 5
def run_E(seed):
    path = f"results/E_seed{seed}.json"
    if os.path.exists(path):
        print(f"seed {seed}: loaded saved results"); return
    copies, n_fit, t0 = 8, 4, time.time()
    train_set = [(a, T) for a in (.10, .25, .40) for T in (-.8, -.4, 0., .4, .8)]
    test_set = [(a, T) for a in (.175, .325) for T in (-.6, -.2, .2, .6)]          # never used for training
    settings = np.array(train_set + test_set)
    is_train = np.tile(np.r_[np.ones(len(train_set), bool), np.zeros(len(test_set), bool)], copies)
    rng = np.random.default_rng(3000 + seed)
    w1, wh = np.tile(settings[:, 0], copies), np.tile(settings[:, 1] / 8, copies)
    spins, _ = simulate(w1, wh, KNIGHT, rng, SWEEPS)
    print(f"  seed {seed} [unseen couplings] simulated ({time.time()-t0:.0f}s)")
    groups, y, out = np.repeat(np.arange(copies), len(settings)), np.column_stack([w1, wh * 8]), {}
    for noise in NOISES:
        z = images_to_z(spins, noise, 3000 + seed, copies, n_fit)
        feats = {"12 bins (image)": np.sqrt(physics_hist(np.where(z > 0, 1, -1))),
                 "reach-1 correlations": correlations(z, half_offsets(1)),
                 "reach-2 correlations": correlations(z, half_offsets(2)),
                 "reach-3 correlations": correlations(z, half_offsets(3)),
                 "conditional weights (reach 2)": conditional_weights(z, 2)}
        for name, X in feats.items():
            p = ridge_fit_predict(X[is_train], y[is_train], X[~is_train], groups[is_train])
            sc_ = r2(y[~is_train], p)
            out[f"{noise}|{name}"] = {"r2_w1": float(sc_[0]), "r2_T": float(sc_[1]),
                                      "y_T": y[~is_train, 1].tolist(), "p_T": p[:, 1].tolist()}
    json.dump(out, open(path, "w"))


for seed in SEEDS:
    run_E(seed)
E = [json.load(open(f"results/E_seed{s}.json")) for s in SEEDS]
names5 = ["12 bins (image)", "reach-1 correlations", "reach-2 correlations", "reach-3 correlations", "conditional weights (reach 2)"]
fig, ax = plt.subplots(1, 3, figsize=(13, 4.1))
rng_j = np.random.default_rng(0)
for k, name in enumerate(["12 bins (image)", "reach-2 correlations"]):
    yT = np.concatenate([e[f"0.12|{name}"]["y_T"] for e in E]); pT = np.concatenate([e[f"0.12|{name}"]["p_T"] for e in E])
    ax[k].scatter(yT + rng_j.normal(0, .012, len(yT)), pT, s=14, alpha=.7, color=["#777777", "#4C72B0"][k])
    ax[k].plot([-.7, .7], [-.7, .7], "k--", lw=1)
    ax[k].set_title(f"{name}: unseen hidden strengths\n(R2 = {np.mean([e[f'0.12|{name}']['r2_T'] for e in E]):.2f})", fontsize=9)
    ax[k].set_xlabel("true total hidden strength"); ax[k].set_ylabel("estimated"); ax[k].set_ylim(-1.2, 1.2)
for j, noise in enumerate(NOISES):
    m = [np.mean([e[f"{noise}|{n}"]["r2_T"] for e in E]) for n in names5]
    sd = [np.std([e[f"{noise}|{n}"]["r2_T"] for e in E]) for n in names5]
    ax[2].bar(np.arange(len(names5)) + (j - .5) * .38, m, .38, yerr=sd, capsize=3, label=f"noise {noise}")
ax[2].set_xticks(range(len(names5))); ax[2].set_xticklabels(["12 bins", "reach 1", "reach 2", "reach 3", "cond.\nweights"], fontsize=8)
ax[2].set_ylabel("R2 on unseen settings (hidden strength)"); ax[2].set_ylim(0, 1); ax[2].legend(fontsize=8)
ax[2].set_title("Experiment 5: estimating unseen couplings", fontsize=9)
fig.tight_layout(); fig.savefig("results/fig_5_unseen_couplings.png", dpi=160); plt.show()
for noise in NOISES:
    print(f"R2 for the unseen hidden strength, noise {noise}: " + ", ".join(
        f"{n[:22]} {np.mean([e[f'{noise}|{n}']['r2_T'] for e in E]):.2f}" for n in names5))

# %% ----------------------------------------------------------------
#@title 11. Run and plot experiment 6
def run_F(seed):
    path = f"results/F_seed{seed}.json"
    if os.path.exists(path):
        print(f"seed {seed}: loaded saved results"); return
    copies, n_fit = 14, 4
    settings = np.array([(.4, .1), (.1, .4), (.25, .25)])                  # (horizontal, vertical) strengths
    rng = np.random.default_rng(4000 + seed)
    wx, wy = np.tile(settings[:, 0], copies), np.tile(settings[:, 1], copies)
    spins, _ = simulate(wy, wx - wy, [(0, 1), (0, -1)], rng, SWEEPS)       # horizontal bonds get the extra strength
    s_idx, offs, out = np.tile(np.arange(3), copies), half_offsets(2), {}
    for noise in NOISES:
        z = images_to_z(spins, noise, 4000 + seed, copies, n_fit)
        feats = {"12 bins": np.sqrt(physics_hist(np.where(z > 0, 1, -1))), "pair correlations": correlations(z, offs)}
        n_ref = copies // 2
        for name, F in feats.items():
            f, hits = F.reshape(copies, 3, -1), []
            ra, rb = f[:n_ref, 0].mean(0), f[:n_ref, 1].mean(0)
            for x, truth in ((f[n_ref:, 0], 0), (f[n_ref:, 1], 1)):
                hits.append(((np.linalg.norm(x - rb, axis=1) < np.linalg.norm(x - ra, axis=1)) == bool(truth)).mean())
            out[f"{noise}|swapped|{name}"] = float(np.mean(hits))
        W = conditional_weights(z, 2)
        for nm, st in (("isotropic", 2), ("anisotropic", 0)):
            for off in ((0, 1), (1, 0)):
                out[f"{noise}|{nm}|{off}"] = float(W[s_idx == st][:, offs.index(off)].mean())
    json.dump(out, open(path, "w"))


for seed in SEEDS:
    run_F(seed)
F = [json.load(open(f"results/F_seed{s}.json")) for s in SEEDS]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for j, noise in enumerate(NOISES):
    vals = [np.mean([f[f"{noise}|swapped|{n}"] for f in F]) * 100 for n in ("12 bins", "pair correlations")]
    ax[0].bar(np.arange(2) + (j - .5) * .38, vals, .38, label=f"noise {noise}")
ax[0].axhline(50, color="k", ls=":", lw=1); ax[0].set_ylim(0, 110)
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["12 bins\n(symmetry built in)", "pair correlations\n(learned, no symmetry told)"], fontsize=9)
ax[0].set_ylabel("horizontal-strong vs vertical-strong (%)   dotted = chance"); ax[0].legend(fontsize=8)
ax[0].set_title("(a) Can it tell a rotated world apart?", fontsize=10)
for k, (nm, label) in enumerate([("isotropic", "symmetric world\n(0.25, 0.25)"), ("anisotropic", "lopsided world\n(horizontal 0.4, vertical 0.1)")]):
    for q, off in enumerate(((0, 1), (1, 0))):
        v = [f[f"0.12|{nm}|{off}"] for f in F]
        ax[1].bar(k + (q - .5) * .36, np.mean(v), .36, yerr=np.std(v), capsize=3, color=["#4C72B0", "#DD8452"][q],
                  label=f"weight of offset {off}" if k == 0 else None)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["symmetric world\n(0.25, 0.25)", "lopsided world\n(horizontal 0.4, vertical 0.1)"], fontsize=9)
ax[1].set_ylabel("learned weight"); ax[1].legend(fontsize=8); ax[1].set_title("(b) Symmetry partners: nearly equal when symmetric, split when not", fontsize=10)
fig.tight_layout(); fig.savefig("results/fig_6_symmetry.png", dpi=160); plt.show()
print("swapped-axes accuracy (%), noise 0.12:", {n: round(np.mean([f[f'0.12|swapped|{n}'] for f in F]) * 100) for n in ("12 bins", "pair correlations")})
for nm in ("isotropic", "anisotropic"):
    print(f"learned weights {nm}: offset (0,1) = {np.mean([f[f'0.12|{nm}|(0, 1)'] for f in F]):.3f}, offset (1,0) = {np.mean([f[f'0.12|{nm}|(1, 0)'] for f in F]):.3f}")

# %% ----------------------------------------------------------------
#@title 12. Run and plot experiment 7
def run_G():
    path = "results/G_timing.json"
    if os.path.exists(path):
        return json.load(open(path))
    n, rng = 60, np.random.default_rng(5)
    spins, _ = simulate(np.full(n, .25), np.full(n, .1), KNIGHT, rng, 20)     # structure is irrelevant for timing
    imgs = render(spins, rng, .12)
    template = tiles(imgs[:30]).mean((0, 1, 2))

    def per_image(f, reps=3):
        f(); t = time.perf_counter()
        for _ in range(reps):
            f()
        return (time.perf_counter() - t) / reps / n * 1000

    out = {"12 bins": per_image(lambda: physics_hist(np.where(project(tiles(imgs), template) > 0, 1, -1))),
           "R2": per_image(lambda: correlations(project(tiles(imgs), template), half_offsets(2))),
           "cond. weights": per_image(lambda: conditional_weights(project(tiles(imgs), template), 2))}
    pool = np.concatenate([windows_one(imgs[i], 3)[::20] for i in range(n)])
    sc_ = StandardScaler().fit(pool)
    for K in (12, 100):
        km = KMeans(K, n_init=2, random_state=0).fit(sc_.transform(pool))
        t = time.perf_counter()
        for im in imgs[:10]:
            km.predict(sc_.transform(windows_one(im, 3)))
        out[f"k-means K={K}"] = (time.perf_counter() - t) / 10 * 1000
    json.dump(out, open(path, "w"))
    return out


G = run_G()
names7 = {"12 bins": "12-bin codebook", "R2": "pair correlations (reach 2)", "cond. weights": "conditional weights",
          "k-means K=12": "k-means windows, K=12", "k-means K=100": "k-means windows, K=100"}
fig, ax = plt.subplots(figsize=(7.5, 4.3))
for key, label in names7.items():
    acc = agg(f"D|2|0.12|{key}")[0]
    ax.scatter(G[key], acc, s=70)
    ax.annotate(label, (G[key], acc), textcoords="offset points", xytext=(6, 5), fontsize=8)
ax.set_xscale("log"); ax.set_xlabel("time per image, raw image to descriptor (ms, log scale)")
ax.set_ylabel("knight's-move world: hidden strength identified (%)"); ax.set_ylim(20, 105); ax.set_xlim(.3, 30)
ax.axhline(100 / 3, color="k", ls=":", lw=1)
ax.set_title("Experiment 7: accuracy vs speed (up and to the left is better)", fontsize=10)
fig.tight_layout(); fig.savefig("results/fig_7_efficiency.png", dpi=160); plt.show()
print("ms per image:", {names7[k]: round(v, 2) for k, v in G.items()})

# %% ----------------------------------------------------------------
#@title 14. Run and plot experiment 8
def run_H(seed):
    path = f"results/H_seed{seed}.json"
    if os.path.exists(path):
        print(f"seed {seed}: loaded saved results"); return
    copies, offs, out = 24, half_offsets(2), {}
    settings = np.array([(.25, 0.), (.25, .12), (.25, -.12)])            # no hidden bond, +, -
    rng = np.random.default_rng(5000 + seed)
    w1, wh = np.tile(settings[:, 0], copies), np.tile(settings[:, 1], copies)
    spins, _ = simulate(w1, wh, KNIGHT, rng, SWEEPS)
    s_idx = np.tile(np.arange(3), copies)
    for noise in NOISES:
        z = images_to_z(spins, noise, 5000 + seed, copies, 6)
        for kind, feat in (("corr", correlations(z, offs)), ("weights", conditional_weights(z, 2))):
            base = feat[s_idx == 0].mean(0)
            for k, sign in ((1, "+"), (2, "-")):
                out[f"{noise}|{kind}|{sign}"] = (feat[s_idx == k].mean(0) - base).tolist()
    json.dump(out, open(path, "w"))


for seed in SEEDS:
    run_H(seed)
H = [json.load(open(f"results/H_seed{s}.json")) for s in SEEDS]
offs = half_offsets(2)
knight_cols = [i for i, o in enumerate(offs) if sorted(map(abs, o)) == [1, 2]]
fig, ax = plt.subplots(2, 2, figsize=(7, 6.6))
for r, (kind, title) in enumerate([("corr", "pair correlations"), ("weights", "learned conditional weights")]):
    lim = max(np.abs(np.mean([h[f"0.12|{kind}|{sg}"] for h in H], 0)).max() for sg in "+-")
    for c, sg in enumerate("+-"):
        ch = np.mean([h[f"0.12|{kind}|{sg}"] for h in H], 0)
        image = np.zeros((5, 5))
        for o, v in zip(offs, ch):
            image[o[0] + 2, o[1] + 2] = image[-o[0] + 2, -o[1] + 2] = v
        ax[r, c].imshow(image, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax[r, c].set_title(f"{title}: change for hidden w = {'+' if sg == '+' else '-'}0.12", fontsize=8)
        ax[r, c].set_xticks(range(5)); ax[r, c].set_xticklabels(range(-2, 3)); ax[r, c].set_yticks(range(5)); ax[r, c].set_yticklabels(range(-2, 3))
        for dy, dx in KNIGHT:
            ax[r, c].add_patch(plt.Rectangle((dx + 1.5, dy + 1.5), 1, 1, fill=False, ec="k", lw=1.2))
fig.suptitle("Experiment 8: where does the hidden knight's-move interaction show up? (boxes = knight offsets)", fontsize=9)
fig.tight_layout(); fig.savefig("results/fig_8_which_neighbours.png", dpi=160); plt.show()
for noise in NOISES:
    for kind, label in (("corr", "pair correlations"), ("weights", "conditional weights")):
        shares = [np.abs(np.array(h[f"{noise}|{kind}|{sg}"])[knight_cols]).sum() / np.abs(np.array(h[f"{noise}|{kind}|{sg}"])).sum() for h in H for sg in "+-"]
        print(f"noise {noise}: share of the change on the knight offsets, {label:20s} {np.mean(shares):.0%}   (even spread would give 33%)")

# %% ----------------------------------------------------------------
#@title 15. Save everything (optional download)
with open("results/summary.csv", "w") as fh:
    fh.write("experiment,key,mean_percent,sd_percent\n")
    for key in sorted({k for b in BC for k in b}):
        m, s = agg(key); fh.write(f"{key.split('|')[0]},{key},{m:.1f},{s:.1f}\n")
shutil.make_archive("results_bundle", "zip", "results")
print("saved all figures (fig_1 ... fig_8), summary.csv and results_bundle.zip in results/")
try:
    from google.colab import files
    files.download("results_bundle.zip")
except ImportError:
    pass
