"""Figures of the README, from saved results (nothing is fitted again). python figures.py -> fig_fit.png, fig_real.png
Needs CASCADE_HUNTERS_DATA and results/{dev,made,t3_features,t3_more,t3_depth}.json (written by fit.py, t3_features.py, t3_more.py and t3_depth.py)."""
import json, pathlib
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import fit, t3
HERE = pathlib.Path(__file__).resolve().parent; OUT = fit.OUT; INK, SOFT = "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c2c2c2", "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.titlesize": 11.5})
R = {k: json.load(open(OUT / f"{k}.json")) for k in ("dev", "made")}

# ---- 1. one hard map, its best cascade with the instrument fitted, and how clear the choice is on every known case
a, s = next(q for q in R["dev"] if q[0]["level"] == "hard"); b = s[0]; pe = fit.load_pseudo(a["id"], "dev"); D, V, G = np.asarray(pe["didv"], float), pe["bias"], pe["gate"]
fit.TH[b["name"]] = (fit.load_theory(b["name"]),); M = fit.Fit(b["name"], D, V, G).model(np.array(b["e"]), np.array(b["g"])); m = np.abs(D).mean(0)
f, ax = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=(1, 1, 1.15)), layout="constrained")
for x, Z, t in zip(ax, (D / m, M / m), ("Test map (simulated microscope, hard level)", "Best of the 86 cascades, instrument fitted")):
    h = x.imshow(Z, origin="lower", aspect="auto", extent=(G[0], G[-1], V[0], V[-1]), vmin=0, vmax=3.5, cmap="magma"); x.set_title(t); x.set_xlabel("gate voltage (V)"); x.set_ylabel("bias (mV)")
f.colorbar(h, ax=ax[1], label="dI/dV (each gate column: mean 1)"); x = ax[2]; rng = np.random.default_rng(0)
for k, (kind, c, mk, lab) in enumerate((("dev", "#257de0", "o", "organisers' development set (60)"), ("made", "#f47230", "s", "new maps of ours (48)"))):
    for j, l in enumerate(("easy", "medium", "hard")):
        q = [r[1]["cost"] / r[0]["cost"] for u, r in R[kind] if u["level"] == l]; x.plot(j + .36 * k - .18 + rng.uniform(-.1, .1, len(q)), q, mk, color=c, ms=6, mec="white", mew=.6, label=lab if j == 0 else None)
x.axhline(1, color=SOFT, ls="--", lw=1.5); x.text(-.45, .3, "1 = no difference", color=SOFT); x.set_yscale("log"); x.set_xticks(range(3), ("easy", "medium", "hard")); x.set_xlabel("difficulty level"); x.set_ylabel("residual of second best / best cascade"); x.set_title("How clear is the choice? (all 108 are right)"); x.legend(frameon=False, loc="upper right", fontsize=10); x.grid(axis="y", color="#e7e7e7"); x.set_axisbelow(True); x.spines[["top", "right"]].set_visible(False); x.set_ylim(.1, 3e11); x.set_xlim(-.5, 2.5)
f.savefig(HERE / "fig_fit.png", dpi=110); plt.close(f); print(a, "second / best", s[1]["cost"] / b["cost"])

# ---- 2. theory and real samples on the same axes, the depth of the resets, and the depth at filling 1 read in three ways (t3_depth.py). The map of Xiao 2026 is not openly licensed: only the depths are shown
T = [("Accurate theory (QMC)", t3.view(t3.qmc_cascade(2))), ("Fast theory (IPT), an example:\n1.06°, ε 6, w0/w1 0.8", t3.view(t3.load_theory("th1.06_xi10_eps6"))), ("Measured, Wong 2020", t3.real_view("wong2020", "fig1c_low_res")), ("Measured, Oh 2021", t3.real_view("oh2021", "fig1c"))]
f = plt.figure(figsize=(14, 8.6), layout="constrained"); top, bot = f.subfigures(2, 1, height_ratios=(1.25, 1)); ax = top.subplots(1, 4, sharey=True); k = abs(t3.E) <= 40
for x, (t, Z) in zip(ax, T):
    N = t3.norm(Z)[k]; h = x.imshow(N.T, origin="lower", aspect="auto", extent=(-40, 40, -3.95, 3.95), vmin=0, vmax=np.nanpercentile(N, 99), cmap="magma"); x.set_title(t); x.set_xlabel("energy or bias (mV)"); x.axvline(0, color="white", lw=.8, ls=":")
ax[0].set_ylabel("electrons per moiré cell")
J = json.load(open(OUT / "t3_features.json")); I = [t3.NAMES.index(f"contrast{q}") for q in (0, 1, 2)]; x, y, q3 = bot.subplots(1, 3, gridspec_kw=dict(width_ratios=(1, 1.45, 1.1)))
for (t, Z), c, ls in zip((T[0], T[2], T[3]), (INK, "#257de0", "#f47230"), ("-", "-", "-")): x.plot(t3.NU, np.nanmean(t3.norm(Z)[abs(t3.E) <= 4], 0), color=c, lw=2, ls=ls, label=t)
x.set_xticks(range(-4, 5)); x.set_xlabel("electrons per moiré cell"); x.set_ylabel("dI/dV within 4 mV (relative)"); x.set_title("Signal at zero bias"); x.set_ylim(0, 6.5); x.legend(frameon=False, fontsize=9.5, ncols=1, loc="upper left"); x.grid(axis="y", color="#e7e7e7")
g = np.array(J["theory"]["T"])[:, I]; y.bar(range(3), np.nanmax(g, 0) - np.nanmin(g, 0), bottom=np.nanmin(g, 0), width=.86, color="#e7e7e7", label="IPT, range over the 86 cascades")
P = [("QMC, no strain", t3.theory_features(t3.qmc_cascade(2))[:2], INK, "D")] + [(f"QMC, 0.15 % strain, {n}", t3.theory_features(t3.qmc_cascade(3), d)[:2], SOFT, m_) for n, d, m_ in (("electrons", 1, "^"), ("holes", -1, "v"))]
P += [(n.replace(" AA", ""), (np.array(J["samples"][n]["x"]), np.array(J["samples"][n]["err"])), c, m_) for n, c, m_ in (("Wong AA electrons", "#257de0", "^"), ("Wong AA holes", "#257de0", "v"), ("Oh AA electrons", "#f47230", "^"), ("Oh AA holes", "#f47230", "v"))]
W = {(q["name"], q["side"]): q for q in json.load(open(OUT / "t3_more.json"))["rows"]}; GREEN = "#1f9d6b"
P += [(f"Xiao {n}", (np.array(W["Xiao, flat-band momentum", n]["x"]), np.array(W["Xiao, flat-band momentum", n]["err"])), GREEN, m_) for n, m_ in (("electrons", "^"), ("holes", "v"))]
for j, (n, (v, e), c, mk) in enumerate(P): y.errorbar(np.arange(3) + .09 * (j - 4), v[I], e[I], fmt=mk, color=c, ms=7, lw=1.5, label=n)
y.set_xticks(range(3), [f"filling {q}" for q in (1, 2, 3)]); y.set_ylabel("depth of the reset"); y.set_title("Depth of every reset (first rule)"); y.set_ylim(-.05, 1.05); y.grid(axis="y", color="#e7e7e7"); y.legend(frameon=False, fontsize=8.5, ncols=1, loc="center left", bbox_to_anchor=(1, .5))
DP = json.load(open(OUT / "t3_depth.json")); D = {(r["name"], r["side"]): r for r in DP["rows"]}; BLUE, ORANGE = "#257de0", "#f47230"; RULE = (("one side", "o", "highest signal before it"), ("lower", "s", "lower of the two maxima"), ("line", "D", "line between the maxima"))
ROWS = [("Theory (QMC), no strain", "QMC, no strain", INK), ("Theory (QMC), 0.15 % strain", "QMC, 0.15 % strain", INK), ("Theory (QMC), other model, 5.8 K", "QMC, 8-band model, 5.8 K", INK), ("Xiao, 0.03 % strain", "Xiao, flat-band momentum", GREEN), ("Oh, 0.4 %", "Oh, AA site", ORANGE), ("Wong, 0.1 %, kit's map", "Wong, AA site", BLUE), ("Wong, authors' finer curve", None, BLUE)]
for i, (t, n, c) in enumerate(ROWS):
    for d, dy in (("electrons", -.17), ("holes", .17)):
        q = [(m, D[n, d][s][r][0]) for r, m, _ in RULE for s in ("normalised, 4 mV", "as measured, 1 mV")] if n else [(m, DP["authors_curve"]["depth"][r]) for r, m, _ in RULE] if d == "electrons" else []
        if q: q3.plot([min(v for _, v in q), max(v for _, v in q)], [i + dy] * 2, color=c, lw=1.5, alpha=.5); [q3.plot(v, i + dy, m, color=c, ms=6, mfc=c if d == "electrons" else "white") for m, v in q]
q3.set_yticks(range(len(ROWS)), [r[0] for r in ROWS]); q3.set_ylim(6.5, -.5); q3.set_xlim(-.05, 1.05); q3.set_xlabel("depth at filling 1"); q3.set_title("Filling 1, three reference levels"); q3.grid(axis="x", color="#e7e7e7")
H = [q3.plot([], [], m, color=SOFT, ms=6, label=l)[0] for _, m, l in RULE] + [q3.plot([], [], "o", color=SOFT, mfc=f, ms=6, label=l)[0] for f, l in ((SOFT, "filled: electrons"), ("white", "open: holes"))]
q3.legend(handles=H, frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(.4, -.17), ncols=2)
for q in (x, y, q3): q.set_axisbelow(True); q.spines[["top", "right"]].set_visible(False)
f.savefig(HERE / "fig_real.png", dpi=100); [print(n, v[I].round(2), e[I].round(2)) for n, (v, e), *_ in P]
