"""Figure of the README. python figure.py RUN -> result.png. RUN = prefix of the saved agent runs on eval/ (lengths_eval.py agent eval RUN 5, then
its table; the close views of the example are kept with CLOSE=...). The examples are chosen by rule:
lengths = the sample with the median length error, its first wide view with at least 3 whole tubes; failure = the sample with the largest, its first wide view; diameters = the close view of the same sample whose diameter error
is the median one; failure = the wide view of S18 with the largest false thick reading. Numbers of the diameters: printed by compare.py, results_eval.csv."""
import csv, itertools, pathlib, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import temtwin
import lengths as L
from agent import Eyes, fields
from lengths_eval import KIT, T
from scope_modes import N, normalise
HERE, RUN, SOFT, OK, CUT, THIN = pathlib.Path(__file__).resolve().parent, sys.argv[1], "#666666", "#ff9a2f", "#4da3ff", "#ff5c7a"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.titlesize": 14})
fig = plt.figure(figsize=(18, 11), layout="constrained"); g = fig.add_gridspec(2, 12, height_ratios=(1, 1.05)); ax = [fig.add_subplot(g[0, 3 * i:3 * i + 3]) for i in range(4)] + [fig.add_subplot(g[1, 4 * i:4 * i + 4]) for i in range(3)]
eyes = Eyes("weights")
C = list(csv.DictReader(open(f"{RUN}_lengths.csv"))); rel = np.array([float(r["ours_300s_nm"]) / float(r["true_median_nm"]) for r in C]); names = [r["sample"] for r in C]; ex, bad = names[int(np.argsort(rel)[len(rel) // 2])], names[int(np.argmax(rel))]


def scope_of(s): return temtwin.open(f"eval-{s}", samples=[(KIT / "eval" / f"{s}.toml").read_text()], seed=5, n=N)


def tubes(truth, x, y, h):
    """The objects there (a tube or a bundle): length nm, diameters nm, points of the axis (m)."""
    G = {}
    for t in truth.tubes(x - h, y - h, x + h, y + h):
        g = G.setdefault(t["bundle"] or t["strand"], [t["length"] * 1e9, {}, []]); g[1][t["strand"]] = t["outer"] * 1e9
        a, b = (np.array(t[q][:2]) for q in "ab"); g[2].append(a + np.linspace(0, 1, 20)[:, None] * (b - a))
    return [(g[0], np.array(list(g[1].values())), np.concatenate(g[2])) for g in G.values()]


def nearest(G, p): return min(G, key=lambda g: np.median(np.hypot(*(g[2][None] - p[:, None]).transpose(2, 0, 1)).min(1)))


def say(a, x, y, text):
    """A label that moves down until it covers no other one."""
    x, y, taken = np.clip(x, 20, N - 20 - 27 * len(text)), np.clip(y, 45, N - 45), a.__dict__.setdefault("taken", [])
    while any(abs(y - v) < 75 and x < u + w and u < x + 27 * len(text) for u, v, w in taken): y += 20
    taken.append((x, y, 27 * len(text))); a.text(x, y, text, fontsize=12, bbox=dict(fc="#ffd24d", ec="none", pad=2))


def wide(a, s, least):
    z = np.load(f"{RUN}_{s}.npz"); R = z["R"]; k = next(i for i in range(len(z["views"])) if len(L.usable(R[R[:, 1] == i, 2:])) >= least)
    x, y = next(itertools.islice(fields(), k, None)); _, truth = scope_of(s); G = tubes(truth, x, y, 4e-6); v = z["views"][k]; rows, lines = L.read(eyes.maps("survey", v), lines=True)
    a.imshow(normalise(v), cmap="gray", vmin=-4, vmax=4); print("wide", s, "view", k + 1, "its length error / median length", rel[names.index(s)].round(3))
    for r, p in zip(rows, lines):
        thin = r[1] <= L.THICK_ENOUGH; a.plot(p[:, 1], p[:, 0], color=THIN if thin else OK if r[3] else CUT, lw=2)
        if not thin and r[3]:
            g = nearest(G, np.c_[x + (p[::10, 1] - N / 2) * L.PX * 1e-9, y + (p[::10, 0] - N / 2) * L.PX * 1e-9]); say(a, r[6] + 14, r[7], f"{r[0] / 1e3:.2f} (true {g[0] / 1e3:.2f})"); print("  read", r[0].round(), "true", round(g[0]), "diameter", r[1].round(2), g[1].round(2))


def close(a, s, choose):
    z, c = np.load(f"{RUN}_{s}.npz"), np.load(f"{RUN}_{s}_close.npz"); K = z["keep"]; _, truth = scope_of(s); G = [nearest(tubes(truth, *q[13:], 3e-7), q[None, 13:]) for q in K]
    read, true = np.exp(K[:, 9]), np.array([np.exp(np.log(g[1]).mean()) for g in G]); i = choose(read, true, np.array([len(g[1]) for g in G])); img = c["x"][int(np.argmin(abs(c["t"] - K[i, 0])))].astype(np.float32)
    a.imshow(normalise(img), cmap="gray", vmin=-4, vmax=4); a.contour(eyes.maps("zoom", img)[0] > .5, [.5], colors=OK, linewidths=1.6); say(a, K[i, 7] + 60, K[i, 8], f"{read[i]:.1f} (true {true[i]:.1f}" + (f", bundle of {len(G[i][1])})" if len(G[i][1]) > 1 else ")"))
    print("close", s, "t", K[i, 0], "read", read[i].round(2), "true", G[i][1].round(2)); return read, true


def false_thick(a, s):
    """The wide view with the largest false diameter among those read there without a close view; needs no saved close views."""
    z = np.load(f"{RUN}_{s}.npz"); K, R = z["keep"], z["R"]; K = K[(K[:, 3] == K[:, 9]) & (K[:, 3] > np.log(6.3))]; _, truth = scope_of(s); G = [nearest(tubes(truth, *q[13:15], 3e-7), q[None, 13:15]) for q in K]
    read, true = np.exp(K[:, 9]), np.array([np.exp(np.log(g[1]).mean()) for g in G]); worst = int(np.argmax(read / true)); print("false", s, [(r.round(1), t.round(1), len(g[1])) for r, t, g in zip(read, true, G)])
    v = z["views"][int(R[np.argmin(abs(R[:, 0] - K[worst, 0])), 1])]; a.imshow(normalise(v), cmap="gray", vmin=-4, vmax=4); a.contour(eyes.maps("survey", v)[0] > .5, [.5], colors=OK, linewidths=1.2)
    for q, r, t, g in zip(K, read, true, G):
        if q[0] == K[worst, 0]: say(a, q[1] + 20, q[2], f"{r:.1f} (true {t:.1f}" + (f", bundle of {len(g[1])})" if len(g[1]) > 1 else ")"))


def ordinary(read, true, n): e = np.where(n == 1, abs(np.log(read / true)), np.inf); return int(np.argsort(e)[(n == 1).sum() // 2])


wide(ax[0], ex, 3); ax[0].set_title(f"Lengths in µm, wide view, sample {ex}"); ax[0].set_xlabel("orange: used      blue: cut by the edge")
close(ax[1], ex, ordinary); ax[1].set_title(f"Diameters in nm, close view, sample {ex}"); ax[1].set_xlabel("field 263 nm; orange: what was marked")
wide(ax[2], bad, 0); ax[2].set_title(f"Failure, lengths, sample {bad}"); ax[2].set_xlabel(f"half the tubes are longer than {float(C[names.index(bad)]['true_median_nm']) / 1e3:.1f} µm, the view is 4.1 µm")
false_thick(ax[3], "S18"); ax[3].set_title("Failure, diameters in nm, sample S18"); ax[3].set_xlabel("a bundle read as one thick tube")
for a in ax[:4]: a.set_xticks([]); a.set_yticks([])
a = ax[4]
for v, c, mk, l in (([.433] * 4, SOFT, "", "reactor log only, no microscope"), ([.483, .405, .288, .227], "#f47230", "s", "histogram of the same tubes"), ([.283, .265, .219, .219], "#257de0", "o", "our method")): a.plot(T, v, mk + ("--" if not mk else "-"), color=c, lw=2 if mk else 1.5, ms=8, mec="white", label=l)
a.set_ylim(0, .62); a.set_ylabel("mean error of the distribution (nm)"); a.set_title("Diameters, 25 evaluation samples")
R = list(csv.DictReader(open(HERE / "results_eval.csv"))); x, y = (np.array([float(r[k]) for r in R]) for k in ("log_only_nm", "ours_300s_nm")); a = ax[5]
a.plot([.01, 2], [.01, 2], "--", color=SOFT, lw=1.5); a.plot(x, y, "o", color="#257de0", ms=8, mec="white"); k = [r["sample"] for r in R].index("S18"); a.annotate("S18: the images\nmade it worse", (x[k], y[k]), (.034, 1.17), va="center", color="#191919", fontsize=12); a.text(.82, .86, "no gain", rotation=44, ha="right", va="bottom", color=SOFT, fontsize=12)
a.set(xscale="log", yscale="log", xlim=(.012, 2), ylim=(.04, 2), xlabel="error from the reactor log only (nm)", ylabel="our error after 300 s (nm)"); a.set_xticks([.02, .1, .5, 1], ["0.02", "0.1", "0.5", "1"]); a.set_yticks([.05, .1, .5, 1], ["0.05", "0.1", "0.5", "1"]); a.minorticks_off(); a.set_title("Diameters, each sample: below the line = better")
a = ax[6]; m = np.array([float(r["true_median_nm"]) for r in C]); pc = lambda k: float(np.mean([100 * float(r[k]) for r in C] / m))
for v, c, mk, l in (([pc("log_only_nm")] * 4, SOFT, "", "reactor log only, no microscope"), ([pc(f"histogram_{t}s_nm") for t in T], "#f47230", "s", "histogram of the lengths read"), ([pc(f"ours_{t}s_nm") for t in T], "#257de0", "o", "our method")): a.plot(T, v, mk + ("--" if not mk else "-"), color=c, lw=2 if mk else 1.5, ms=8, mec="white", label=l)
a.set_ylim(0, None); a.set_ylabel("mean error (% of the median length)"); a.set_title("Lengths, the same samples and views")
for a in (ax[4], ax[6]): a.set_xscale("log"); a.set_xticks(T, T); a.minorticks_off(); a.set_xlabel("microscope time (s)"); a.legend(frameon=False, loc="lower left", fontsize=12)
for a in ax[4:]: a.spines[["top", "right"]].set_visible(False); a.grid(color="#e7e7e7"); a.set_axisbelow(True)
fig.savefig(HERE / "result.png", dpi=90)
