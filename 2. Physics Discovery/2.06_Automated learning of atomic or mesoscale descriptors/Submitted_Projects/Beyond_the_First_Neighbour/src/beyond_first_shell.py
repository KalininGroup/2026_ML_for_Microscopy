"""Beyond the first shell: does a 12-bin first-neighbour codebook still work when the physics
lives OUTSIDE it?    

BACKGROUND IN ONE PARAGRAPH
Two kinds of atoms sit on a grid.  Unlike neighbours cost energy, so the surface forms patterns.
The challenge's physics codebook describes every atom by itself + its 4 touching neighbours
(12 distinct patterns).  That summary already contains pair information up to offset (2,0), but it
cannot see a pair at the 'knight's move' offset (2,1).  Rama's hint: a first-neighbour descriptor
should lose information about longer-range interactions.  We test exactly that, with two worlds
that differ only in WHERE a hidden extra interaction lives:
    INSIDE  : touching + diagonal pairs   (offset (1,1), inside the 12-bin cross)
    OUTSIDE : touching + knight's move    (offset (2,1), outside the 12-bin cross)
and compare descriptors that are NOT told the geometry.


STM-like renderer, tile projection to one number per atom, the 12-bin codebook + its bond-count
identity check, the 12 displacement correlations, the conditional (predict-the-hidden-atom) weights
and the shuffle-null selection of learned directions.
WHAT IS NEW HERE
(1) A simulator valid for interactions of ANY range (pilot.py's batched trick needs range 1) with a
    built-in brute-force self-test and an equilibration trace.
(2) The inside-vs-outside experiment, repeated over several seeds (mean +- sd).
(3) 'Where does the change show up?' maps, a CSV and two figures.

Run:   python3 beyond_first_shell.py            (about 3 minutes, 3 seeds)
       python3 beyond_first_shell.py --quick    (about 1 minute, 1 seed)
"""
import argparse
import contextlib
import csv
import io
import time
from itertools import product

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pilot as P                                   

N, FRACTION = P.N, .45
OFFSETS = P.OFFSETS                                 # the 12 'half-plane' offsets of the 5x5 window
TOUCH = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DIAG = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
KNIGHT = [(2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2)]
FAMILIES = {                                        # name -> (hidden offsets, hidden strengths)
    "inside (diagonal, offset 1,1)": (DIAG, [-.15, 0., .15]),
    "outside (knight, offset 2,1)": (KNIGHT, [-.12, 0., .12]),
}
W_TOUCH = [.10, .25, .40]
NOISES = [.12, .30]


def half(offset):                                   # map an offset to its half-plane partner
    return offset if offset > (0, 0) else (-offset[0], -offset[1])


# ------------------------------------------------------------------------------------------
# 1. Simulator for any interaction range:  H/kT = sum_k w_k * (number of unlike pairs at offset k)
#    Many independent small worlds evolve together; each step swaps one random pair per world.
# ------------------------------------------------------------------------------------------
def neighbour_table(offsets):
    sites = np.arange(N * N).reshape(N, N)
    return np.stack([np.roll(sites, (-dy, -dx), (0, 1)).ravel() for dy, dx in offsets], 1)


def local_energy(s, row, site, nbr, w):
    """Energy of all bonds that touch one atom (per world)."""
    return (w * (s[row[:, None], nbr[site]] != s[row, site][:, None])).sum(1)


def simulate(w_touch, w_far, far, rng, sweeps=200, every=25):
    worlds, size = len(w_touch), N * N
    s = np.ones((worlds, size), np.int8)
    s[:, round(FRACTION * size):] = -1
    s = rng.permuted(s, axis=1)                                   # random start, fixed composition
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
        if (step + 1) % (every * size) == 0:                       # equilibration trace
            g = s.reshape(worlds, N, N)
            trace.append(((g != np.roll(g, 1, 1)).mean((1, 2)) + (g != np.roll(g, 1, 2)).mean((1, 2))) / 2)
    return s.reshape(worlds, N, N), np.array(trace)


def self_test(rng):
    """Brute-force check: the fast local energy change equals the change of the TOTAL energy,
    including swaps of atoms that are touching or a knight's move apart."""
    far, worlds = KNIGHT + DIAG, 6
    offsets = TOUCH + far
    nbr = neighbour_table(offsets)
    # one strength per bond class (a bond has ONE strength, seen from both ends), as in real runs
    class_w = rng.uniform(-.5, .5, (worlds, 3))
    w = np.concatenate([np.repeat(class_w[:, :1], 4, 1), np.repeat(class_w[:, 1:2], len(KNIGHT), 1),
                        np.repeat(class_w[:, 2:], len(DIAG), 1)], 1)
    s = rng.choice(np.array([-1, 1], np.int8), (worlds, N * N))
    row = np.arange(worlds)

    def total(spins):
        g = spins.reshape(worlds, N, N)
        return sum(w[:, k] * (g != np.roll(g, (-dy, -dx), (1, 2))).sum((1, 2))
                   for k, (dy, dx) in enumerate(offsets)) / 2          # each bond appears twice

    for dy, dx in [(0, 1), (2, 1), (1, 1), (0, 0), (7, 5)]:           # includes interacting pairs
        i = rng.integers(0, N * N, worlds)
        j = ((i // N + dy) % N) * N + (i % N + dx) % N
        before_local = local_energy(s, row, i, nbr, w) + local_energy(s, row, j, nbr, w)
        before_total = total(s)
        si, sj = s[row, i].copy(), s[row, j].copy()
        s[row, i], s[row, j] = sj, si
        d_local = local_energy(s, row, i, nbr, w) + local_energy(s, row, j, nbr, w) - before_local
        np.testing.assert_allclose(d_local, total(s) - before_total, atol=1e-9)
    print("self-test passed: fast energy change == brute-force total energy change")


# ------------------------------------------------------------------------------------------
# 2. Scoring (same rule as pilot.py: nearest reference setting, Euclidean; square-root for bins)
# ------------------------------------------------------------------------------------------
def score(features, grid, n_ref, n_test, hist=False):
    f = features.reshape(-1, len(grid), features.shape[-1])
    lib = f[-n_test - n_ref:-n_test].mean(0)
    tests = f[-n_test:].reshape(-1, f.shape[-1])
    if hist:
        tests, lib = np.sqrt(tests), np.sqrt(lib)
    guess = grid[np.linalg.norm(tests[:, None] - lib, axis=2).argmin(1)]
    truth = np.tile(grid, (n_test, 1))
    return {"both": (guess == truth).all(1).mean(),
            "hidden": (guess[:, 1] == truth[:, 1]).mean(),
            "hidden_mae": np.abs(guess[:, 1] - truth[:, 1]).mean()}


def run_family(name, seed, n_fit, n_ref, n_test, sweeps, rows, maps):
    far, strengths = FAMILIES[name]
    grid = np.array(list(product(W_TOUCH, strengths)))
    copies = n_fit + n_ref + n_test
    rng = np.random.default_rng(seed)
    w1, wh = np.tile(grid[:, 0], copies), np.tile(grid[:, 1], copies)
    spins, trace = simulate(w1, wh, far, rng, sweeps)
    strong = (w1 == W_TOUCH[-1]) & (wh == strengths[-1])
    mid = len(trace) // 2 - 1                                          # checkpoint at half the run
    print(f"  [{name}] seed {seed}: unlike-bond fraction (strongest setting) at sweep "
          f"{25 * (mid + 1)} -> {25 * len(trace)}: {trace[mid, strong].mean():.4f} -> {trace[-1, strong].mean():.4f}")
    hist_true, _ = P.physics(spins)
    split = n_fit * len(grid)
    for noise in NOISES:
        rr = np.random.default_rng(seed ^ 100)
        batches = (P.tiles(P.render(b, rr, noise)) for b in np.split(spins, copies))
        train = np.concatenate([next(batches) for _ in range(n_fit)])
        template = train.mean((0, 1, 2))
        z = np.concatenate([P.project(train, template)] + [P.project(t, template) for t in batches])
        corr = P.correlations(z)
        image_hist, _ = P.physics(np.where(z > 0, 1, -1))
        with contextlib.redirect_stdout(io.StringIO()):               # pilot.py prints loadings
            _, learned = P.fit_modes(z[:split], np.random.default_rng(10))
        weights = P.conditional_weights(z)
        methods = {"12 bins, true spins (ceiling)": (hist_true, True),
                   "12 bins, image (baseline)": (image_hist, True),
                   "window correlations (12 offsets)": (corr, False),
                   "conditional weights (12 offsets)": (weights, False)}
        if learned.shape[1]:
            methods["learned directions"] = (corr @ learned, False)
        for method, (feat, is_hist) in methods.items():
            res = score(feat, grid, n_ref, n_test, is_hist)
            rows.append({"family": name, "seed": seed, "noise": noise, "method": method, **res})
        # 'where does the change show up?'  (labels are used for this diagnostic only)
        hidden_cols = [OFFSETS.index(o) for o in sorted({half(o) for o in far})]
        for kind, feat in [("corr", corr), ("weights", weights)]:
            for a in W_TOUCH:
                base = feat[(w1 == a) & (wh == 0)].mean(0)
                for v in (strengths[0], strengths[-1]):
                    change = feat[(w1 == a) & (wh == v)].mean(0) - base
                    maps.append({"family": name, "noise": noise, "kind": kind, "w1": a, "v": v,
                                 "change": change, "share": np.abs(change[hidden_cols]).sum() / np.abs(change).sum(),
                                 "chance": len(hidden_cols) / 12})


def summarise(rows, maps):
    methods = list(dict.fromkeys(r["method"] for r in rows))
    print("\nTEST 1: identify the setting of an unknown image (mean +- sd over seeds)")
    for family in FAMILIES:
        for noise in NOISES:
            print(f"\n{family}, image noise {noise}")
            print(f"  {'descriptor':36s}{'both right':>14s}{'hidden right':>16s}{'hidden MAE':>12s}")
            for m in methods:
                sel = [r for r in rows if r["family"] == family and r["noise"] == noise and r["method"] == m]
                if not sel:
                    continue
                b, h, e = (np.array([r[k] for r in sel]) for k in ("both", "hidden", "hidden_mae"))
                print(f"  {m:36s}{b.mean():8.0%} +-{b.std():3.0%}{h.mean():10.0%} +-{h.std():3.0%}{e.mean():12.3f}")
    print("\nTEST 2: share of the change (when the hidden interaction is switched on) that lands on the"
          "\n        hidden offsets themselves; uniform spread would give the 'chance' value")
    for family in FAMILIES:
        for noise in NOISES:
            for kind, label in [("corr", "window correlations"), ("weights", "conditional weights")]:
                sel = [m for m in maps if m["family"] == family and m["noise"] == noise and m["kind"] == kind]
                print(f"  {family:32s} noise {noise:<5} {label:22s}{np.mean([m['share'] for m in sel]):6.0%}"
                      f"   (chance {sel[0]['chance']:.0%})")


def make_figures(rows, maps, outdir):
    methods = ["12 bins, image (baseline)", "window correlations (12 offsets)", "learned directions "]
    colours = ["#999999", "#4C72B0", "#C44E52"]
    fig, axes = plt.subplots(1, len(NOISES), figsize=(9, 3.6), sharey=True)
    for ax, noise in zip(axes, NOISES):
        for k, (m, c) in enumerate(zip(methods, colours)):
            means, sds = [], []
            for family in FAMILIES:
                v = [r["hidden"] for r in rows if r["family"] == family and r["noise"] == noise and r["method"] == m]
                means.append(np.mean(v) * 100); sds.append(np.std(v) * 100)
            ax.bar(np.arange(2) + (k - 1) * .26, means, .26, yerr=sds, color=c, capsize=3, label=m)
        ax.axhline(100 / 3, color="k", ls=":", lw=1)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["hidden interaction\nINSIDE the 12-bin cross", "hidden interaction\nOUTSIDE the 12-bin cross"], fontsize=8)
        ax.set_title(f"image noise {noise}", fontsize=9); ax.set_ylim(0, 100)
    axes[0].set_ylabel("hidden strength identified (%)\n(dotted line = chance)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{outdir}/fig_inside_vs_outside.png", dpi=170); plt.close(fig)

    family = "outside (knight, offset 2,1)"
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 6.4))
    for r, (kind, title) in enumerate([("corr", "window correlations"), ("weights", "conditional weights")]):
        images, vs = [], sorted({m["v"] for m in maps if m["family"] == family})
        for v in (vs[0], vs[-1]):
            sel = [m["change"] for m in maps if m["family"] == family and m["noise"] == NOISES[0]
                   and m["kind"] == kind and m["v"] == v and m["w1"] == W_TOUCH[1]]
            image = np.zeros((5, 5))
            for o, val in zip(OFFSETS, np.mean(sel, 0)):
                image[o[0] + 2, o[1] + 2] = image[-o[0] + 2, -o[1] + 2] = val
            images.append((v, image))
        lim = max(np.abs(im).max() for _, im in images)
        for c, (v, image) in enumerate(images):
            ax[r, c].imshow(image, cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax[r, c].set_title(f"{title}: change for hidden w = {v:+.2f}", fontsize=8)
            ax[r, c].set_xticks(range(5)); ax[r, c].set_xticklabels(range(-2, 3), fontsize=7)
            ax[r, c].set_yticks(range(5)); ax[r, c].set_yticklabels(range(-2, 3), fontsize=7)
            for dy, dx in KNIGHT:
                ax[r, c].add_patch(plt.Rectangle((dx + 1.5, dy + 1.5), 1, 1, fill=False, ec="k", lw=1.2))
    fig.suptitle("Where does the hidden knight's-move interaction show up? (boxes = knight offsets)", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{outdir}/fig_neighbour_maps.png", dpi=170); plt.close(fig)


def main(seeds=3, sweeps=200, quick=False, out="."):
    if quick:
        seeds, sweeps = 1, 100
    n_fit, n_ref, n_test = 6, 6, 10                                   # same split as pilot.py
    start = time.time()
    self_test(np.random.default_rng(0))
    rows, maps = [], []
    for k in range(seeds):
        for name in FAMILIES:
            run_family(name, 1000 + 17 * k, n_fit, n_ref, n_test, sweeps, rows, maps)
        print(f"seed {k + 1}/{seeds} done, {time.time() - start:.0f}s elapsed", flush=True)
    summarise(rows, maps)
    with open(f"{out}/results.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["family", "seed", "noise", "method", "both", "hidden", "hidden_mae"])
        writer.writeheader(); writer.writerows(rows)
    make_figures(rows, maps, out)
    print(f"\nSaved results.csv, fig_inside_vs_outside.png, fig_neighbour_maps.png ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--sweeps", type=int, default=200)
    parser.add_argument("--quick", action="store_true", help="1 seed, 100 sweeps")
    parser.add_argument("--out", default=".", help="folder for csv and figures")
    main(**vars(parser.parse_args()))
