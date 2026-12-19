"""Report figures for task 2.3 from existing data and saved predictions only (no retraining, CPU only).
Writes figures/source_*.png, figures/model_*.png, figures/dev_scores.png, figures/pinned_fraction.png.
The baseline's per-cascade correlations (cheap: 300 items x 86 templates) are cached in cache/baseline_corr.npz."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if os.path.basename(os.path.dirname(os.path.abspath(__file__)))=="_checks" else os.path.dirname(os.path.abspath(__file__)))
import os
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only (fit.py picks cuda when visible)
import common, csv, json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import cascade_hunters as ch
from cascade_hunters.io import gate_to_nu
from cascade_hunters import score as S

O = common.SOL; P = O + "/predictions"; F = O + "/figures"; D = common.DATA
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9})
LEVELS = ["easy", "medium", "hard"]
C = dict(base="#4a6fa5", cnn="#d1495b", fit="#2e933c", grey="#888888")
IDX = ch.theory_index(); NAMES = [r["name"] for r in IDX]
TH = np.array([r["theta"] for r in IDX]); EP = np.array([r["eps"] for r in IDX]); WW = np.array([r["w0w1"] for r in IDX])
ANS = ch.dev_answers()


# figure selection: no arguments = all figures; otherwise e.g. `schematic pinned identifiability` (only these are independent)
SEL = set(sys.argv[1:]) or None
FULL = SEL is None
def want(n):
    return FULL or n in SEL
# xiao2026 and yu2022 are not openly licensed: excluded from figures unless INCLUDE_RESTRICTED=1
RESTRICTED = set() if os.environ.get("INCLUDE_RESTRICTED", "0") == "1" else {"xiao2026", "yu2022"}
def open_ds(rows, key="dataset"):
    return [r for r in rows if r[key] not in RESTRICTED]


def save(fig, name, dpi=120):
    fig.savefig(f"{F}/{name}", dpi=dpi, bbox_inches="tight"); plt.close(fig); print("wrote", name)


def read_csv(path):
    with open(path) as f:
        return {r["id"]: dict(theta=float(r["theta"]), eps=float(r["eps"]), w0w1=float(r["w0w1"])) for r in csv.DictReader(f)}


def cidx(r):
    return int(np.flatnonzero((np.abs(TH - r["theta"]) < 1e-6) & (np.abs(EP - r["eps"]) < 1e-6) & (np.abs(WW - r["w0w1"]) < 1e-6))[0])


def near(a, b):
    return abs(a["theta"] - b["theta"]) <= 0.02 + 1e-9 and abs(a["eps"] - b["eps"]) <= 1 + 1e-9 and abs(a["w0w1"] - b["w0w1"]) < 1e-6


def exact(a, b):
    return all(abs(a[k] - b[k]) < 1e-6 for k in ("theta", "eps", "w0w1"))


def lab(r):
    return f"θ={r['theta']:.2f}°, ε={r['eps']:.0f}, w0/w1={r['w0w1']:.1f}"


# ---------------------------------------------------------------- data
if FULL:
    dev_ids = ch.pseudo_ids("dev"); test_ids = ch.pseudo_ids("test")
    test_level = {i: ch.load_pseudo(i, "test")["meta"]["level"] for i in test_ids}
    base_dev, base_test = read_csv(P + "/baseline_dev.csv"), read_csv(P + "/baseline_test.csv")
    cnn_dev, cnn_test = read_csv(P + "/cnn_map_dev.csv"), read_csv(P + "/submission_test.csv")
    fit_dev = read_csv(P + "/templatefit_dev.csv")
    post_dev, post_test = np.load(P + "/cnn_dev_posterior.npy"), np.load(P + "/cnn_test_posterior.npy")
    tf = json.load(open(P + "/templatefit_dev_score.json"))
    assert tf["names"] == NAMES
    tf_corr = np.array([tf["corr"][i] for i in dev_ids])

    from cascade_hunters.baseline import Baseline, prep as bprep
    B = Baseline()
    cache = O + "/cache/baseline_corr.npz"
    if os.path.exists(cache):
        z = np.load(cache); bc_dev, bc_test = z["dev"], z["test"]
    else:
        def corrs(ids, split):
            out = []
            for i in ids:
                pe = ch.load_pseudo(i, split); s = B.scores(pe["didv"], pe["gate"]); out.append([s[n] for n in NAMES])
            return np.array(out)
        bc_dev, bc_test = corrs(dev_ids, "dev"), corrs(test_ids, "test"); np.savez(cache, dev=bc_dev, test=bc_test)
    # consistency: argmax of cached baseline correlations = saved baseline predictions
    assert all(NAMES[int(np.argmax(c))] == NAMES[cidx(base_dev[i])] for c, i in zip(bc_dev, dev_ids))

    # ---------------------------------------------------------------- source: pseudo-experiments
    def show_map(ax, M, x, y, title, xlabel, cmap="magma", clabel=None, pct=(1, 99)):
        lo, hi = np.nanpercentile(M, pct)
        im = ax.imshow(M, origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi, extent=[x[0], x[-1], y[0], y[-1]],
                       interpolation="nearest")
        ax.set_title(title, fontsize=8); ax.set_xlabel(xlabel); ax.set_ylabel("bias (mV)")
        cb = plt.colorbar(im, ax=ax, pad=0.02); cb.ax.tick_params(labelsize=7)
        if clabel:
            cb.set_label(clabel, fontsize=7)


    fig, axs = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, lev in zip(axs[0], LEVELS):
        i = next(k for k in dev_ids if ANS[k]["level"] == lev and ANS[k]["profile"] == "mixed") if any(
            ANS[k]["level"] == lev and ANS[k]["profile"] == "mixed" for k in dev_ids) else next(k for k in dev_ids if ANS[k]["level"] == lev)
        pe = ch.load_pseudo(i, "dev")
        show_map(ax, pe["didv"], pe["gate"], pe["bias"], f"dev/{i}  [{lev}, profile {ANS[i]['profile']}]\ntruth {lab(ANS[i])}",
                 "gate (V)   (nominal ν = V_g / 9.5 V)", clabel="dI/dV (nS)")
    for ax, lev in zip(axs[1], LEVELS):
        i = next(k for k in test_ids if test_level[k] == lev)
        pe = ch.load_pseudo(i, "test")
        show_map(ax, pe["didv"], pe["gate"], pe["bias"], f"test/{i}  [{lev}]  (answer hidden)\nours {lab(cnn_test[i])}",
                 "gate (V)   (nominal ν = V_g / 9.5 V)", clabel="dI/dV (nS)")
    fig.suptitle("Pseudo-experiments as given to participants: raw dI/dV(V_bias, V_gate), Wong-2020 grid (0.8 mV × 1 V); "
                 "colour 1–99th percentile.\nGate range varies per item (columns outside the true ν = −4…4 are removed). "
                 "Dev: first 'mixed'-profile item per level; test: first item per level (sorted ids).", fontsize=9)
    fig.tight_layout(); save(fig, "source_pseudo.png")

    # ---------------------------------------------------------------- source: real experiments
    real = [("wong2020", "fig1c_low_res", "STM, AA site"), ("wong2020", "fig3a", "STM, AB site"), ("oh2021", "fig1c", "STM, AA site"),
            ("choi2021natphys", "fig4a", "STM, AB site"), ("xiao2026", "fig4a", "QTM, flat-band k"), ("zhang2026", "fig1b", "planar tunnelling")]
    real = open_ds([dict(dataset=d, p=p_, k=k_) for d, p_, k_ in real])
    real = [(r["dataset"], r["p"], r["k"]) for r in real]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, (ds, pn, kind) in zip(axs.ravel(), real):
        e = ch.load_experiment(ds, pn); pm = e["panel_meta"]; u = pm.get("units", {})
        M = np.nan_to_num(np.asarray(e["didv"], float)); b = np.asarray(e["bias"], float)
        if "gate" in e:
            x = np.asarray(e["gate"], float); xl = "gate (V)"
            g = pm.get("gate_to_filling", {}); vpn = g.get("V_per_nu")
            if vpn:
                xl += f"   ({vpn:g} V per ν)"
        else:
            x = np.arange(M.shape[1]); xl = "gate step (ν per pixel in nu_2d)"
        o = np.argsort(x); x, M = x[o], M[:, o]
        if b[0] > b[-1]:
            b, M = b[::-1], M[::-1]
        th = pm.get("twist_angle_deg")
        show_map(ax, M, x, b, f"{ds} {pn} ({kind})\nθ measured = {th if th else 'n/a'}°;  {M.shape[0]}×{M.shape[1]} px",
                 xl, cmap="viridis", clabel="dI/dV: " + str(u.get("didv", "a.u."))[:28])
    fig.suptitle("Real experiments (raw arrays as provided in data/2.3/.../experiment/; colour 1–99th percentile, no normalisation). "
                 "Our blind fits use these after\nper-column normalisation and the panel's own gate→ν calibration.", fontsize=9)
    fig.tight_layout(); save(fig, "source_real.png", dpi=105)

    # ---------------------------------------------------------------- source: theory library
    fig = plt.figure(figsize=(13, 4.2)); gs = fig.add_gridspec(1, 4, width_ratios=[1.1, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    for w, mk in [(0.7, "s"), (0.8, "o"), (0.9, "^")]:
        s = WW == w
        ax.scatter(EP[s] + (w - 0.8) * 1.6, TH[s], marker=mk, s=28, label=f"w0/w1 = {w} ({s.sum()})", edgecolor="k", lw=0.4)
    ax.set_xlabel("ε (markers offset by w0/w1)"); ax.set_ylabel("θ (deg)"); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    ax.set_title(f"IPT grid: {len(IDX)} cascades = 86 classes\n(all ξ = 10 nm, T = 11.6 K)", fontsize=8)
    for k, nm in enumerate(["th1.06_xi10_eps4", "th1.06_xi10_eps10"]):
        c = ch.load_theory(nm); s = np.abs(c.w) <= 75; a = fig.add_subplot(gs[1 + k])
        A = c.Af[:, s].T
        a.imshow(A, origin="lower", aspect="auto", cmap="magma", extent=[c.nu[0], c.nu[-1], c.w[s][0], c.w[s][-1]],
                 vmax=np.percentile(A, 99))
        a.set_title(f"IPT A_f(ω, ν): {nm}\n(ν<0 = particle–hole mirror)", fontsize=8); a.set_xlabel("filling ν"); a.set_ylabel("ω (meV)")
    q = np.loadtxt(f"{D}/theory/qmc/cascade_plot_2/aw_tot.dat")
    nu = np.unique(np.round(q[:, 0] - 12, 4)); w = np.unique(q[:, 1]); A = q[:, 2].reshape(len(nu), len(w)); s = np.abs(w) <= 75
    a = fig.add_subplot(gs[3]); a.imshow(A[:, s].T, origin="lower", aspect="auto", cmap="magma", extent=[nu[0], nu[-1], w[s][0], w[s][-1]],
                                         vmax=np.percentile(A[:, s], 99))
    a.set_title("CT-QMC reference cascade_plot_2\n(total A(ω, ν), model parameters not stated)", fontsize=8); a.set_xlabel("filling ν"); a.set_ylabel("ω (meV)")
    fig.suptitle("Theory library (data/2.3/.../theory/). Strong (ε=4) vs weak (ε=10) interaction at θ=1.06°: the f-peak cascade resets at integer ν.", fontsize=9)
    fig.tight_layout(); save(fig, "source_theory.png")

if want("schematic"):
    # ---------------------------------------------------------------- schematic
    fig, ax = plt.subplots(figsize=(13, 6.65)); ax.set_xlim(0, 13); ax.set_ylim(-0.35, 6.3); ax.axis("off")


    def box(x, y, w, h, txt, fc, fs=7.8, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", fc=fc, ec="k", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)


    def arr(x0, y0, x1, y1, txt=None):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.1))
        if txt:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, txt, ha="center", fontsize=7)


    ax.text(0.1, 6.0, "A  SBI CNN (submitted)", fontsize=10, fontweight="bold", color=C["cnn"])
    box(0.1, 4.3, 2.3, 1.4, "Organiser simulator\n(params_for + make_pseudo)\n86 cascades × 4 profiles\n× 3 levels, jitter 0.7–1.3\ntrain seeds 1, 2, 3 (120k)\nval seed 999 (6k)", "#fbe3e6")
    box(2.8, 4.3, 2.3, 1.4, "Preprocess\n|V| ≤ 60 mV, clip ≥ 0,\ncolumn → unit mean,\nplace at V_g on −50…50 V,\nmask channel, log(x+0.1)\n→ 2 × 150 × 101", "#fbe3e6")
    box(5.5, 4.3, 2.3, 1.4, "6-stage CNN (width 48→192)\n+ MLP 512 → softmax(86)\nAdamW one-cycle, 4 epochs,\nlabel smoothing 0.02,\np–h flip augmentation", "#fbe3e6")
    box(8.2, 4.3, 2.2, 1.4, "Posterior p(cascade | map)\nTTA: average with\np–h flipped map", "#fbe3e6")
    box(10.8, 4.3, 2.1, 1.4, "MAP grid point\n(θ, ε, w0/w1)\nσ = posterior std,\nfloors 0.004° / 0.15 / 0.01", "#fbe3e6", bold=False)
    for x in (2.4, 5.1, 7.8, 10.4):
        arr(x, 5.0, x + 0.4, 5.0)
    ax.text(0.1, 3.75, "B  Physics template fit (second method; shares the template library; also used for the real data)", fontsize=10, fontweight="bold", color=C["fit"])
    box(0.1, 1.9, 2.3, 1.5, "86 IPT cascades\nA_f + r_cf·A_c,\nbroadening variants\ndev: σ_E ∈ {0, 1.5, 3} meV,\nr_cf ∈ {0, 0.25}", "#e2f2e4")
    box(2.8, 1.9, 2.6, 1.5, "Render on data grid with\nfitted miscalibration (dev/QMC box):\nV_cnp ±1.4 V, lever arm ±8 %,\nc_nl ±0.14 V/ν², dE0 ±1.4 meV,\ntip gating γ ±1.4 meV/ν", "#e2f2e4")
    box(0.1, 1.2, 8.1, 0.58, "real-data box: V_cnp ±4 V, lever ±15 %, c_nl ±0.4 V/ν², dE0 ±6 meV, γ ±3 meV/ν; σ_E ∈ {0, 3, 6, 10} meV, r_cf ∈ {0, 0.3};\n"
        "512 random + 3 refinements; column-block bootstrap (200).  QMC reference: dev box with these σ_E / r_cf variants", "#f3faf4", fs=6.8)
    box(5.8, 1.9, 2.4, 1.5, "Prepare like baseline\n(clip, column norm.,\n1.5 meV smoothing);\nPearson corr. with data", "#e2f2e4")
    box(8.6, 1.9, 2.2, 1.5, "Random search (256)\n+ 2 local refinement\nrounds per cascade\n→ best corr per cascade", "#e2f2e4")
    box(11.2, 1.9, 1.7, 1.5, "argmax corr\n→ grid point;\ngap to 2nd best\n= robustness", "#e2f2e4")
    for x0, x1 in ((2.4, 2.8), (5.4, 5.8), (8.2, 8.6), (10.8, 11.2)):
        arr(x0, 2.65, x1, 2.65)
    ax.text(0.1, 0.95, "Organiser baseline (bar to beat)", fontsize=10, fontweight="bold", color=C["base"])
    box(0.1, -0.2, 12.8, 1.0, "Same 86 cascades rendered with NO distortion at the nominal calibration ν = V_g / 9.5 V; same preparation; "
        "pick the highest Pearson correlation.\nIt ignores gate offset / lever arm / non-linearity, bias offset and tip gating "
        "— which is where it fails (hard and 'miscalibrated' items).", "#e3ebf6", fs=8)
    LKP = next((q for q in (O + "/src/_checks/leak_check.json", O + "/_checks/leak_check.json") if os.path.exists(q)), None)
    LK = json.load(open(LKP)) if LKP else None
    if LK:
        wb_rel = sorted(v["rel_rms"] for v in LK["nearest"].values() if v["profile"] == "warm-broad")
        close = [v for v in wb_rel if v < 0.01]
        ax.text(6.5, -0.75, f"Training/val: our seeds 1, 2, 3 (40k each), 999 (6k). No dev map is an exact copy of any training/val simulation "
                f"(checked against all {LK['n_sim']:,} draws with the same cascade, level and profile);\n{len(close)} of {len(wb_rel)} low-noise warm-broad dev items have "
                f"a near-identical same-cascade training map ({min(close):.2%}–{max(close):.2%} rel. RMS), as expected for that profile. Overlap with the test split (secret seed) was not checked.",
                ha="center", fontsize=7.5, style="italic")
    save(fig, "model_schematic.png")

if FULL:
    # ---------------------------------------------------------------- dev scores (moved from summarize.py)
    dev_scores = {"Baseline (organiser)": S.score(S._read(P + "/baseline_dev.csv"), ANS),
                  "A: SBI CNN, MAP (submitted)": S.score(S._read(P + "/cnn_map_dev.csv"), ANS),
                  "A: SBI CNN, expected-near decision": S.score(S._read(P + "/cnn_near_dev.csv"), ANS),
                  "B: physics template fit": S.score(S._read(P + "/templatefit_dev.csv"), ANS)}
    cols = [C["base"], C["cnn"], "#f2a7b3", C["fit"]]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    x = np.arange(3); wb = 0.8 / len(dev_scores)
    for k, ((n, r), col) in enumerate(zip(dev_scores.items(), cols)):
        ax[0].bar(x + k * wb, [r[l]["near"] for l in LEVELS], wb, color=col, label=f"{n}  (overall {r['overall']:.3f})")
        ax[1].bar(x + k * wb, [r[l]["exact"] for l in LEVELS], wb, color=col)
    for a, t in zip(ax, ["near-hit rate (official metric; |Δθ|≤0.02°, |Δε|≤1, same w0/w1)", "exact-hit rate (all three equal)"]):
        a.set_xticks(x + 0.4 - wb / 2); a.set_xticklabels([f"{l}\n(n=20)" for l in LEVELS]); a.set_ylim(0, 1.05); a.set_title(t)
        a.axhline(1, color="k", lw=0.5)
    ax[0].set_ylabel("rate on dev split")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(*ax[0].get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=2, frameon=False); save(fig, "dev_scores.png")

    # ---------------------------------------------------------------- dev examples: observed vs best-matching cascade
    nu_f = B.nu_fine; bsel = B.bias[np.abs(B.bias) <= 60]
    dev_lev = np.array([ANS[i]["level"] for i in dev_ids])
    true_k = np.array([cidx(ANS[i]) for i in dev_ids])
    base_k = np.array([cidx(base_dev[i]) for i in dev_ids]); cnn_k = np.array([cidx(cnn_dev[i]) for i in dev_ids])
    base_near = np.array([near(base_dev[i], ANS[i]) for i in dev_ids])
    # selection rule: per level, the baseline miss with the most negative baseline margin corr(true) - max corr(others);
    # plus the dev item where our CNN is least confident.
    bmar = np.array([c[t] - np.max(np.delete(c, t)) for c, t in zip(bc_dev, true_k)])
    pbest = post_dev[np.arange(len(dev_ids)), cnn_k]
    sel = []
    for lev in LEVELS:
        m = np.flatnonzero((dev_lev == lev) & ~base_near)
        if len(m):
            sel.append((m[np.argmin(bmar[m])], f"worst baseline miss ({lev})"))
    j = int(np.argmin(pbest))
    sel = [(k, w + ("; also least-confident CNN item" if k == j else "")) for k, w in sel]
    if j not in [k for k, _ in sel]:
        sel.append((j, "least-confident CNN item"))
    # the template fit's only dev miss (a genuine failure of method B), if any
    fit_miss = [k for k, i in enumerate(dev_ids) if not exact(fit_dev[i], ANS[i]) and k not in [s for s, _ in sel]]
    if fit_miss:
        sel.append((fit_miss[0], "template fit's exact miss (B picks a near neighbour)"))
    fig, axs = plt.subplots(len(sel), 4, figsize=(14, 3.0 * len(sel)))
    for row, (j, why) in zip(axs, sel):
        i = dev_ids[j]; pe = ch.load_pseudo(i, "dev"); X = bprep(pe["didv"], pe["bias"]); nun = pe["gate"] / 9.5
        ext = lambda xx: [xx[0], xx[-1], bsel[0], bsel[-1]]
        row[0].imshow(X, origin="lower", aspect="auto", cmap="magma", extent=ext(nun), vmax=np.percentile(X, 99.5))
        row[0].set_title(f"observed dev/{i} [{ANS[i]['level']}, {ANS[i]['profile']}]\n{why}", fontsize=8)
        for a, k, t, col in [(row[1], true_k[j], "truth = ours (CNN MAP)", C["cnn"]), (row[2], base_k[j], "baseline pick", C["base"])]:
            T = B.cand[NAMES[k]]; a.imshow(T, origin="lower", aspect="auto", cmap="magma", extent=ext(nu_f), vmax=np.percentile(T, 99.5))
            a.set_xlim(nun[0], nun[-1])
            a.set_title(f"{t}: {lab(dict(theta=TH[k], eps=EP[k], w0w1=WW[k]))}\nclean template (nominal calibration)", fontsize=8, color=col)
        for a in row[:3]:
            a.set_xlabel("nominal ν = V_g / 9.5 V"); a.set_ylabel("bias (mV)")
        # bar: ranking of all 86 by baseline corr and by template-fit corr; CNN posterior
        a = row[3]; kf = int(np.argmax(tf_corr[j]))
        o = [k for k in np.argsort(-bc_dev[j]) if k not in (true_k[j], kf)][:5] + [true_k[j]] + ([kf] if kf != true_k[j] else [])
        o = sorted(o, key=lambda k: -bc_dev[j][k])
        yy = np.arange(len(o))[::-1]
        a.barh(yy + 0.2, bc_dev[j][o], 0.4, color=[C["cnn"] if k == true_k[j] else C["base"] for k in o], label="baseline corr (nominal cal.)")
        a.barh(yy - 0.2, tf_corr[j][o], 0.4, color=[C["cnn"] if k == true_k[j] else C["fit"] for k in o], alpha=0.55, label="template-fit corr (fitted cal.)")
        a.set_yticks(yy); a.set_yticklabels([f"{TH[k]:.2f}/{EP[k]:.0f}/{WW[k]:.1f}" + (" ✓" if k == true_k[j] else "") + (" B" if k == kf else "")
                                              for k in o], fontsize=7)
        from matplotlib.patches import Patch
        hd = [Patch(color=C["base"], label="baseline corr (nominal cal.)"), Patch(color=C["fit"], alpha=0.55, label="B: template-fit corr (fitted cal.)"),
              Patch(color=C["cnn"], label="true cascade (both methods)")]
        lo = min(bc_dev[j][o].min(), tf_corr[j][o].min()); a.set_xlim(lo - 0.05, 1.0)
        a.set_title(f"truth (✓, red), B's pick (B) + top baseline candidates\nθ/ε/w0w1; CNN p(MAP) = {pbest[j]:.3f}; "
                    f"fit gap 1st−2nd = {np.sort(tf_corr[j])[-1] - np.sort(tf_corr[j])[-2]:.3f}", fontsize=8)
        a.set_xlabel("Pearson correlation")
    fig.suptitle("Dev items: observed (prepared like the baseline: clip, column-normalised, 1.5 meV smoothing) vs clean templates of the true "
                 "cascade (= our pick on all 60 dev items) and of the baseline's pick.\nThe baseline matches a shifted/stretched cascade because it "
                 "assumes the nominal gate calibration; the template fit recovers the truth once the miscalibration is fitted.", fontsize=9)
    fig.tight_layout(rect=(0, 0.025, 1, 1)); fig.legend(handles=hd, loc="lower right", ncol=3, fontsize=8, frameon=False)
    fig.savefig(f"{F}/model_dev_examples.png", dpi=80, bbox_inches="tight"); plt.close(fig); print("wrote model_dev_examples.png")

    # ---------------------------------------------------------------- per-parameter accuracy + signed errors (dev)
    meths = [("Baseline", base_dev, C["base"]), ("A: SBI CNN (MAP)", cnn_dev, C["cnn"]), ("B: template fit", fit_dev, C["fit"])]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.0), gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
    a = axs[0]; params = [("theta", "θ exact"), ("eps", "ε exact"), ("w0w1", "w0/w1 exact"), (None, "all three\n(exact hit)")]
    xs = np.arange(len(params)); wb = 0.26
    for k, (n, pr, col) in enumerate(meths):
        v = []
        for p, _ in params:
            ok = [(abs(pr[i][p] - ANS[i][p]) < 1e-6) if p else exact(pr[i], ANS[i]) for i in dev_ids]
            v.append(np.mean(ok))
        a.bar(xs + k * wb, v, wb, color=col, label=n)
        for xx, vv in zip(xs + k * wb, v):
            a.text(xx, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=6.5)
    a.set_xticks(xs + wb); a.set_xticklabels([t for _, t in params]); a.set_ylim(0, 1.18); a.set_ylabel("fraction of 60 dev items")
    a.set_title("Per-parameter accuracy on dev (all levels pooled)"); a.legend(fontsize=7, loc="upper center", ncol=3, frameon=False)
    rng = np.random.default_rng(0)
    for a, p, unit, step in [(axs[1], "theta", "Δθ (deg)", 0.02), (axs[2], "eps", "Δε", 1)]:
        for lv, mk in zip(LEVELS, ["o", "s", "^"]):
            m = dev_lev == lv
            d = np.array([base_dev[i][p] - ANS[i][p] for i in np.array(dev_ids)[m]])
            a.scatter(d + rng.uniform(-0.15, 0.15, len(d)) * step, rng.uniform(-0.3, 0.3, len(d)) + LEVELS.index(lv), marker=mk,
                      color=C["base"], s=18, alpha=0.8)
            a.text(0.02, LEVELS.index(lv) + 0.42, (f"mean {d.mean():+.3f}°" if p == "theta" else f"mean {d.mean():+.2f}") + f", {np.mean(np.abs(d) > 1e-6):.0%} ≠ 0",
                   fontsize=7, ha="left", transform=a.get_yaxis_transform())
        a.axvline(0, color=C["cnn"], lw=2, label="ours (CNN MAP): 0 on all 60")
        a.axvspan(-step, step, color="0.9", zorder=0, label="near-hit tolerance")
        a.set_yticks(range(3)); a.set_yticklabels(LEVELS); a.set_xlabel(f"signed error {unit} = predicted − true"); a.set_ylim(-0.6, 2.7)
        a.set_title(f"Baseline signed error in {unit.split()[0]} (jittered)"); a.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); save(fig, "model_param_accuracy.png")

    # ---------------------------------------------------------------- robustness: margins
    def top2gap(M):
        s = np.sort(M, 1); return s[:, -1] - s[:, -2]


    fig, axs = plt.subplots(1, 3, figsize=(14, 4.0))
    a = axs[0]
    p1d = np.sort(post_dev, 1); p1t = np.sort(post_test, 1)
    bins = np.linspace(0.95, 0.995, 19)
    a.hist(p1d[:, -1] - p1d[:, -2], bins, color=C["cnn"], alpha=0.8, label=f"dev (n={len(dev_ids)})", density=True)
    a.hist(p1t[:, -1] - p1t[:, -2], bins, histtype="step", color="k", lw=1.4, label=f"test (n={len(test_ids)})", density=True)
    a.set_xlabel("CNN posterior margin p(best) − p(2nd best)"); a.set_ylabel("density")
    a.set_title(f"A: CNN posterior margin\nmin dev {np.min(p1d[:, -1] - p1d[:, -2]):.3f}, min test {np.min(p1t[:, -1] - p1t[:, -2]):.3f}"
                "  (ceiling ≈ 0.98 from label smoothing)"); a.legend(fontsize=7, loc="upper left")
    a = axs[1]
    tm = np.array([c[t] - np.max(np.delete(c, t)) for c, t in zip(tf_corr, true_k)])
    for vals, col, nm, off in [(bmar, C["base"], "baseline (nominal calibration)", -0.12), (tm, C["fit"], "B: template fit (fitted calibration)", 0.12)]:
        for lv in LEVELS:
            m = dev_lev == lv
            a.scatter(vals[m], np.full(m.sum(), LEVELS.index(lv) + off) + rng.uniform(-0.07, 0.07, m.sum()), color=col, s=16, alpha=0.8,
                      label=nm if lv == "easy" else None)
    a.axvline(0, color="k", lw=0.8); a.set_yticks(range(3)); a.set_yticklabels(LEVELS)
    a.set_xlabel("corr(true cascade) − max corr(any other cascade)"); a.text(-0.003, 2.45, "← wrong", ha="right", fontsize=7)
    a.text(0.003, 2.45, "right →", ha="left", fontsize=7)
    a.set_title(f"Correlation margin of the truth on dev\nbaseline wrong on {np.sum(bmar < 0)}/60, template fit wrong on {np.sum(tm < 0)}/60")
    a.legend(fontsize=7, loc="lower center", ncol=2, frameon=False); a.set_ylim(-1.0, 2.7)
    a = axs[2]
    ag = np.array([exact(base_test[i], cnn_test[i]) for i in test_ids])
    gt = top2gap(bc_test); gd = top2gap(bc_dev)
    bins = np.linspace(0, max(gt.max(), gd.max()) * 1.02, 25)
    a.hist(gd[base_k == true_k], bins, color=C["base"], alpha=0.45, density=True, label=f"dev: baseline right (n={np.sum(base_k == true_k)})")
    a.hist(gd[base_k != true_k], bins, color=C["base"], histtype="step", lw=1.8, density=True, label=f"dev: baseline wrong (n={np.sum(base_k != true_k)})")
    a.hist(gt[ag], bins, color="0.5", alpha=0.35, density=True, label=f"test: baseline = ours (n={ag.sum()})")
    a.hist(gt[~ag], bins, color="k", histtype="step", lw=1.2, ls="--", density=True, label=f"test: baseline ≠ ours (n={(~ag).sum()})")
    a.set_xlabel("baseline gap: best − 2nd-best correlation"); a.set_ylabel("density (each group normalised)")
    a.set_title("Baseline's own confidence (gap) is small where it\nis wrong (dev) and where it disagrees with us (test)")
    a.legend(fontsize=7)
    fig.tight_layout(); save(fig, "model_margin.png")

    # ---------------------------------------------------------------- test: where we and the baseline disagree
    t_lev = np.array([test_level[i] for i in test_ids])
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.0), gridspec_kw=dict(width_ratios=[1.2, 1, 1.1]))
    a = axs[0]; xs = np.arange(3); wb = 0.2
    dev_ex = [np.mean([exact(base_dev[i], ANS[i]) for i in dev_ids if ANS[i]["level"] == l]) for l in LEVELS]
    dev_nr = [np.mean([near(base_dev[i], ANS[i]) for i in dev_ids if ANS[i]["level"] == l]) for l in LEVELS]
    te_ex = [np.mean([exact(base_test[i], cnn_test[i]) for i in test_ids if test_level[i] == l]) for l in LEVELS]
    te_nr = [np.mean([near(base_test[i], cnn_test[i]) for i in test_ids if test_level[i] == l]) for l in LEVELS]
    org_ex, org_nr = [0.89, 0.80, 0.57], [0.99, 0.96, 0.71]
    for k, (v, col, hatch, nm) in enumerate([(te_ex, "0.35", None, "test: baseline = ours (exact)"),
                                             (org_ex, "0.75", None, "test: organiser-reported baseline exact"),
                                             (te_nr, "0.35", "//", "test: baseline near ours"),
                                             (org_nr, "0.75", "//", "test: organiser-reported baseline near")]):
        a.bar(xs + (k - 1.5) * wb, v, wb, color="white" if hatch else col, edgecolor=col, hatch=hatch, label=nm, lw=1.2)
    a.plot(xs - 1.5 * wb, dev_ex, "o", color=C["base"], ms=5, label="dev: baseline exact (n=20/level)")
    a.set_xticks(xs); a.set_xticklabels([f"{l} (n={np.sum(t_lev == l)})" for l in LEVELS])
    a.set_ylim(0, 1.05); a.set_ylabel("fraction of items")
    a.set_title("Agreement with baseline ≈ baseline's reported accuracy: we keep the\nanswers it gets right; says nothing about the 59 items where we differ", fontsize=8.5)
    a.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    a = axs[1]
    dis = [i for i in test_ids if not exact(base_test[i], cnn_test[i])]
    cats = {"θ only": 0, "ε only": 0, "w0/w1 only": 0, "θ+ε": 0, "two incl. w0/w1": 0, "all three": 0}
    for i in dis:
        d = [abs(base_test[i][p] - cnn_test[i][p]) > 1e-6 for p in ("theta", "eps", "w0w1")]
        if sum(d) == 3: cats["all three"] += 1
        elif d[0] and d[1]: cats["θ+ε"] += 1
        elif sum(d) == 2: cats["two incl. w0/w1"] += 1
        else: cats[["θ only", "ε only", "w0/w1 only"][d.index(True)]] += 1
    a.barh(list(cats)[::-1], list(cats.values())[::-1], color="0.4")
    for y, v in enumerate(list(cats.values())[::-1]):
        a.text(v + 0.3, y, str(v), va="center", fontsize=7)
    a.set_xlabel("number of test items"); a.set_title(f"Which parameters differ\n({len(dis)}/{len(test_ids)} test items disagree, "
                                                      f"{sum(not near(base_test[i], cnn_test[i]) for i in test_ids)} beyond near tolerance)")
    a = axs[2]
    for lv, mk in zip(LEVELS, ["o", "s", "^"]):
        ii = [i for i in dis if test_level[i] == lv]
        dt = np.array([base_test[i]["theta"] - cnn_test[i]["theta"] for i in ii]); de = np.array([base_test[i]["eps"] - cnn_test[i]["eps"] for i in ii])
        a.scatter(dt + rng.uniform(-0.003, 0.003, len(ii)), de + rng.uniform(-0.2, 0.2, len(ii)), marker=mk, s=22, alpha=0.75, label=f"{lv} ({len(ii)})")
    a.add_patch(plt.Rectangle((-0.02, -1), 0.04, 2, fc="0.9", ec="none", zorder=0, label="near tolerance"))
    a.axhline(0, color="k", lw=0.5); a.axvline(0, color="k", lw=0.5)
    a.set_xlabel("θ_baseline − θ_ours (deg)"); a.set_ylabel("ε_baseline − ε_ours")
    a.set_title("Signed difference on disagreeing test items (jittered)"); a.legend(fontsize=7)
    fig.tight_layout(); save(fig, "model_test_disagreement.png")

if want("pinned"):
    # ---------------------------------------------------------------- pinned fraction (moved from features_compare.py, fixed layout)
    fc = json.load(open(P + "/features_compare.json")); fc["real"] = open_ds(fc["real"]); grid = fc["ipt_grid"]; fq = fc["qmc_cascade_plot_2"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for w, mk in [(0.7, "s"), (0.8, "o"), (0.9, "^")]:
        g = [x for x in grid if x["w0w1"] == w]
        sc = ax.scatter([x["eps"] + (w - 0.8) * 2 for x in g], [x["pinned_frac"] for x in g], c=[x["theta"] for x in g], marker=mk,
                        cmap="viridis", label=f"IPT grid (A_f), w0/w1={w}", edgecolor="k", lw=0.3)
    plt.colorbar(sc, label="θ (deg)")
    ax.axhline(fq["pinned_frac"], color="r", ls="--", lw=1.6, label="CT-QMC reference (cascade_plot_2; total A)")
    STM = ("wong2020", "oh2021", "choi2021natphys")
    stm = [x for x in fc["real"] if x["dataset"] in STM]; oth = [x for x in fc["real"] if x["dataset"] not in STM]
    scol = ["k", "#555555", "#8c564b", "#1f77b4", "#9467bd"]; ocol = ["#e377c2", "#ff7f0e", "#17becf"]
    for k, (x, col) in enumerate(zip(stm, scol)):
        ax.axhline(x["pinned_frac"] + 0.003 * k, color=col, ls="-", lw=1.2, label=f"STM: {x['dataset']} {x['panel']} ({x['pinned_frac']:.2f})")
    for k, (x, col) in enumerate(zip(oth, ocol)):
        ax.axhline(x["pinned_frac"] - 0.003 * (k + 1), color=col, ls=":", lw=1.6, label=f"other probe: {x['dataset']} {x['panel']} ({x['pinned_frac']:.2f})")
    ax.set_xlabel("ε (markers offset by w0/w1)"); ax.set_ylabel("pinned fraction of |ν| ≤ 3.9\n(strongest peak within 4 meV of E_F)")
    ax.set_ylim(-0.03, 0.75)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.22, 0.5))
    pf = [x["pinned_frac"] for x in grid]; rs = [x["pinned_frac"] for x in stm]; ro = [x["pinned_frac"] for x in oth]
    rng_ = lambda v: f"{min(v):.2f}–{max(v):.2f}" if len(set(np.round(v, 2))) > 1 else f"{v[0]:.2f}"
    ax.set_title(f"Pinned-window fraction: IPT grid (A_f) {min(pf):.2f}–{max(pf):.2f} vs CT-QMC (total A) {fq['pinned_frac']:.2f}; "
                 f"real STM maps {rng_(rs)}" + (f", other probes {rng_(ro)}" if ro else "") +
                 (" (open-licence datasets only)" if RESTRICTED else "") + "\n"
                 "(different observables for IPT and QMC; on real maps the strongest peak is a Hubbard-like band, so the feature is not usable there; "
                 "real lines offset by ≤0.012 for visibility)", fontsize=7.5)
    fig.tight_layout(); save(fig, "pinned_fraction.png")

if FULL:
    # ---------------------------------------------------------------- test items where we and the baseline disagree (examples)
    # selection rule: the 3 hard test items with the largest |θ_baseline − θ_ours| (ties: larger |Δε|, then id order)
    hard_dis = [i for i in dis if test_level[i] == "hard"]
    hard_dis = sorted(hard_dis, key=lambda i: (-abs(base_test[i]["theta"] - cnn_test[i]["theta"]), -abs(base_test[i]["eps"] - cnn_test[i]["eps"]), i))[:3]
    fig, axs = plt.subplots(len(hard_dis), 3, figsize=(12, 3.0 * len(hard_dis)))
    tpos = {i: k for k, i in enumerate(test_ids)}
    for row, i in zip(axs, hard_dis):
        j = tpos[i]; pe = ch.load_pseudo(i, "test"); X = bprep(pe["didv"], pe["bias"]); nun = pe["gate"] / 9.5
        ko, kb = cidx(cnn_test[i]), cidx(base_test[i])
        ext = lambda xx: [xx[0], xx[-1], bsel[0], bsel[-1]]
        row[0].imshow(X, origin="lower", aspect="auto", cmap="magma", extent=ext(nun), vmax=np.percentile(X, 99.5))
        row[0].set_title(f"observed test/{i} [hard] (answer hidden)", fontsize=8)
        for a, k, t, col in [(row[1], ko, f"ours (CNN MAP, p = {post_test[j, ko]:.3f})", C["cnn"]), (row[2], kb, f"baseline pick (p_CNN = {post_test[j, kb]:.1e})", C["base"])]:
            T = B.cand[NAMES[k]]; a.imshow(T, origin="lower", aspect="auto", cmap="magma", extent=ext(nu_f), vmax=np.percentile(T, 99.5))
            a.set_xlim(nun[0], nun[-1])
            a.set_title(f"{t}: {lab(dict(theta=TH[k], eps=EP[k], w0w1=WW[k]))}\nclean template (nominal cal.); baseline corr {bc_test[j, k]:.3f}",
                        fontsize=8, color=col)
        for a in row:
            a.set_xlabel("nominal ν = V_g / 9.5 V"); a.set_ylabel("bias (mV)")
    fig.suptitle("Test items where we and the baseline disagree most (rule: the 3 hard items with the largest |θ_baseline − θ_ours|). "
                 "Truth is hidden, so neither pick can be checked;\nmethod B (GPU template fit) was not run on test items. Observed map prepared like the baseline.",
                 fontsize=9)
    fig.tight_layout(); fig.savefig(f"{F}/model_test_examples.png", dpi=90, bbox_inches="tight"); plt.close(fig); print("wrote model_test_examples.png")

if want("identifiability"):
    # ---------------------------------------------------------------- real data: identifiability and θ consistency
    if not FULL:
        dev_ids = ch.pseudo_ids("dev"); tf = json.load(open(P + "/templatefit_dev_score.json")); assert tf["names"] == NAMES
        tf_corr = np.array([tf["corr"][i] for i in dev_ids]); rng = np.random.default_rng(0)
    RF = open_ds(json.load(open(P + "/real_fits/real_fits.json")))
    spec = [r for r in RF if "spectral" in r["kind"]]
    tfs = np.sort(tf_corr, 1); dev_top, dev_gap = tfs[:, -1], tfs[:, -1] - tfs[:, -2]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    a = axs[0]
    a.scatter(dev_top, dev_gap, color="0.6", s=18, label=f"dev pseudo-experiments (B; 59/60 exact, 60/60 near)")
    a.axhline(np.percentile(dev_gap, 10), color="0.6", ls=":", lw=1, label=f"dev 10th percentile of gap ({np.percentile(dev_gap, 10):.3f})")
    mk = {"wong2020": "o", "oh2021": "o", "choi2021natphys": "D", "zhang2026": "s", "xiao2026": "^", "qmc_reference": "P"}
    SHORT = {("wong2020", "fig1c_low_res"): "Wong lo-res", ("wong2020", "fig1c_high_res"): "Wong hi-res", ("wong2020", "fig3a"): "Wong 3a",
             ("oh2021", "fig1c"): "Oh 1c", ("choi2021natphys", "fig4a"): "Choi 4a", ("zhang2026", "fig1b"): "Zhang 1b",
             ("xiao2026", "fig4a"): "Xiao 4a (QTM)", ("xiao2026", "fig4b"): "Xiao 4b (QTM)", ("qmc_reference", "cascade_plot_2"): "CT-QMC"}
    OFF_R = {"Wong lo-res": (-75, -4), "Wong hi-res": (10, -3), "Wong 3a": (-70, 6), "Oh 1c": (-30, 12), "Choi 4a": (8, 6), "Zhang 1b": (10, -4)}
    OFF_L = {"Wong lo-res": (6, 2), "Wong hi-res": (-118, -3), "Wong 3a": (-62, 4), "Oh 1c": (6, -10), "Choi 4a": (6, 2), "Zhang 1b": (6, 2),
             "Xiao 4a (QTM)": (6, 4), "Xiao 4b (QTM)": (6, 2), "CT-QMC": (-8, -13)}
    for r in spec:
        same = (r["dataset"], r["panel"]) in (("wong2020", "fig1c_low_res"), ("wong2020", "fig1c_high_res"), ("oh2021", "fig1c"))
        m = "*" if same else mk.get(r["dataset"], "o"); col = "#d1495b" if same else ("#7b3294" if r["dataset"] == "qmc_reference" else "#2e933c")
        a.scatter(r["corr"], r["corr_gap_to_2nd"], marker=m, s=110 if m == "*" else 55, color=col, edgecolor="k", lw=0.5, zorder=3)
        sh = r.get("boot_best_share")
        nm = SHORT[(r["dataset"], r["panel"])]
        a.annotate(nm + (f", share {sh:.2f}" if sh is not None else ""), (r["corr"], r["corr_gap_to_2nd"]),
                   xytext=OFF_L[nm], textcoords="offset points", fontsize=6.8)
    a.set_xlabel("best correlation (template fit, best of 86 cascades)"); a.set_ylabel("gap: best − 2nd-best correlation")
    a.set_yscale("log"); a.set_xlim(0, 1.08)
    a.set_title("Identifiability: real panels have far lower correlation than dev (STM 0.46–0.64 vs 0.92–1.00)\n"
                "and mostly gaps below dev's 10th percentile; share = bootstrap win rate of the best; red stars = same device", fontsize=8)
    a.legend(fontsize=7, loc="upper center")
    a = axs[1]
    from matplotlib.colors import Normalize
    nrm = Normalize(4, 10); cm = plt.get_cmap("viridis")
    pts = [r for r in spec if r.get("theta_measured")]
    for k, r in enumerate(pts):
        same = (r["dataset"], r["panel"]) in (("wong2020", "fig1c_low_res"), ("wong2020", "fig1c_high_res"), ("oh2021", "fig1c"))
        xm = r["theta_measured"] + (k - len(pts) / 2) * 0.002
        a.errorbar(xm, r["theta"], yerr=r["theta_sigma"], fmt="*" if same else "o", ms=13 if same else 7, color=cm(nrm(r["eps"])),
                   mec="#d1495b" if same else "k", mew=1.2, ecolor="0.5", capsize=2, zorder=3)
        nm = SHORT[(r["dataset"], r["panel"])]
        a.annotate(f"{nm} ε{r['eps']:.0f} w{r['w0w1']}", (xm, r["theta"]), xytext=OFF_R[nm], textcoords="offset points", fontsize=6.8)
    for r in [r for r in RF if "mu(nu)" in r["kind"] and r.get("theta_measured")]:
        a.scatter(r["theta_measured"], r["theta"], marker="x", s=40, color=cm(nrm(r["eps"])), zorder=3)
        a.annotate(f"μ {r['dataset'][:-4].capitalize()} {r['theta_measured']}°", (r["theta_measured"], r["theta"]), xytext=(-20, -12), textcoords="offset points", fontsize=6.5)
    a.plot([0.96, 1.16], [0.96, 1.16], "k--", lw=0.8, label="fitted = measured")
    a.axhspan(0.995, 1.105, color="0.95", zorder=0, label="IPT grid θ range")
    a.set_xlim(0.96, 1.16); a.set_ylim(0.97, 1.14); a.set_xlabel("measured θ (deg, from panel meta; points at equal θ offset horizontally by ≤ 0.006° for visibility)"); a.set_ylabel("blind-fit θ (deg) ± bootstrap σθ")
    sm = plt.cm.ScalarMappable(norm=nrm, cmap=cm); plt.colorbar(sm, ax=a, label="fitted ε")
    a.set_title("Fitted vs measured twist angle. Red-edged stars: Wong 2020 low-/high-res and Oh 2021\n"
                "(same device per task text) land on three different grid points; ×: μ(ν) fits (no σ)", fontsize=8)
    a.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); save(fig, "model_real_identifiability.png")

if FULL:
    # ---------------------------------------------------------------- Wong 2020 low-res blind fit (redrawn from real_fits.json, CPU)
    import torch
    from fit import Library, render_best, prep as fprep
    from cascade_hunters.features import ridge
    from cascade_hunters._pseudoexp import broaden
    rw = next(r for r in RF if r["dataset"] == "wong2020" and r["panel"] == "fig1c_low_res")
    e = ch.load_experiment("wong2020", "fig1c_low_res"); nu_w = gate_to_nu(e["gate"], e["panel_meta"]); dd = np.nan_to_num(np.asarray(e["didv"], float))
    o = np.argsort(nu_w); nu_w, dd = nu_w[o], dd[:, o]; keep = (nu_w >= -4.2) & (nu_w <= 4.2); nu_w, dd = nu_w[keep], dd[:, keep]
    bw = np.asarray(e["bias"], float); emax = min(60.0, 0.98 * np.abs(bw).max())
    lib1 = Library.__new__(Library); lib1.names = [rw["best"]]; lib1.nu = np.round(np.arange(-4, 4.0001, 0.1), 2)
    sig, rcf = rw["variant"]["sigma_E"], rw["variant"]["r_cf"]; lib1.variants = ((sig, rcf),)
    c1 = ch.load_theory(rw["best"]); s1 = np.abs(c1.w) <= 95.0; lib1.w = c1.w[s1]
    ii = np.array([np.argmin(np.abs(c1.nu - n)) for n in lib1.nu]); L1 = (c1.Af + rcf * c1.Ac)[ii]
    if sig > 0:
        L1 = broaden(L1, c1.w, 0.0, 0.0, sig)
    lib1.L = torch.tensor(L1[:, s1][None, None], dtype=torch.float32)
    best1 = dict(names=[rw["best"]], var=[0], **{k: [v] for k, v in rw["nuisance"].items()})
    M, nu_fit = render_best(lib1, best1, 0, bw, nu_w, emax)
    Y, bb = fprep(dd, bw, emax); R = Y - M
    yc = (Y - Y.mean()).ravel(); mc = (M - M.mean()).ravel(); corr_chk = float(yc @ mc / np.linalg.norm(yc) / np.linalg.norm(mc))
    col_corr = np.array([np.corrcoef(Y[:, j], M[:, j])[0, 1] for j in range(Y.shape[1])])
    rd, rt = ridge(Y, bb), ridge(M, bb)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    ext = [nu_w[0], nu_w[-1], bb[0], bb[-1]]
    for a, (Z, t) in zip(ax[:3], [(Y, "data (prepared: clip, column-normalised, 1.5 meV smoothing)"),
                                  (M, f"best of 86: {rw['best']}\nwith fitted calibration, σ_E={sig:g} meV, r_cf={rcf:g}"),
                                  (R, "residual data − theory")]):
        res_ = "resid" in t
        im = a.imshow(Z, aspect="auto", origin="lower", extent=ext, cmap="RdBu_r" if res_ else "magma",
                      vmin=(-np.abs(R).max() if res_ else 0), vmax=(np.abs(R).max() if res_ else np.percentile(Y, 99.5)))
        a.set_title(t, fontsize=8); a.set_xlabel("ν from the panel's gate calibration (9.48 V/ν)"); a.set_ylabel("bias (mV)")
    ax[0].plot(nu_w, rd, "c.", ms=2, label="per-column ridge (argmax)"); ax[1].plot(nu_w, rt, "c.", ms=2, label="per-column ridge (argmax)")
    ax[0].legend(fontsize=6.5, loc="lower left")
    ax[3].plot(nu_w, col_corr, "k-"); ax[3].set_ylim(min(-0.2, np.nanmin(col_corr) - 0.05), 1); ax[3].axhline(0, color="0.6", lw=0.6)
    ax[3].set_xlabel("ν (panel calibration; theory uses fitted calibration)"); ax[3].set_ylabel("per-column correlation")
    ax[3].set_title(f"overall corr {corr_chk:.3f} (fit: {rw['corr']:.3f}); θ measured {rw['theta_measured']}°", fontsize=8)
    fig.suptitle(f"wong2020 fig1c_low_res: blind fit θ={rw['theta']:.2f}°, ε={rw['eps']:.0f}, w0/w1={rw['w0w1']} "
                 f"(nuisances: V_cnp {rw['nuisance']['V_cnp']:+.1f} V, lever {rw['nuisance']['dV']:+.0%}, dE0 {rw['nuisance']['dE0']:+.1f} meV, "
                 f"γ {rw['nuisance']['gamma']:+.1f} meV/ν)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{F}/real_wong2020_fig1c_low_res.png", dpi=90); plt.close(fig); print("wrote real_wong2020_fig1c_low_res.png", corr_chk)

    # numbers used in the report text
    print(json.dumps(dict(test_exact_agree=float(ag.mean()), test_near_agree=float(np.mean([near(base_test[i], cnn_test[i]) for i in test_ids])),
                          n_disagree=len(dis), cats=cats, te_ex=te_ex, te_nr=te_nr, dev_base_exact=dev_ex, dev_base_near=dev_nr,
                          cnn_min_margin_dev=float(np.min(p1d[:, -1] - p1d[:, -2])), cnn_min_margin_test=float(np.min(p1t[:, -1] - p1t[:, -2])),
                          cnn_pbest_dev=[float(p1d[:, -1].min()), float(p1d[:, -1].max())], cnn_pbest_test=[float(p1t[:, -1].min()), float(p1t[:, -1].max())],
                          base_wrong_dev=int(np.sum(bmar < 0)), fit_wrong_dev=int(np.sum(tm < 0)), fit_min_margin=float(tm.min()),
                          fit_median_margin=float(np.median(tm)), sel=[(dev_ids[j], w) for j, w in sel]), indent=1, default=str))
