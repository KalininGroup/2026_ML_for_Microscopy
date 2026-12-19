"""Task 3, steps 1b-3: cascade features (t3.features) of the 86 IPT cascades, of the QMC reference and of the real maps; the solver bias per feature
(IPT minus QMC at the same parameters); a blind fit of every real sample on the features, with the bias as systematic error; Wong 2020 against Oh 2021.
Nothing here reads twist_angle_deg: that comparison is t3_twist.py, written and run afterwards.
python t3_features.py -> results/t3_features.json, t3_features.png and t3_maps.png in this folder, printed tables"""
import json, pathlib
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import t3
from t3 import NAMES, GROUP

HERE = pathlib.Path(__file__).parent
SAMPLES = [("wong2020", "fig1c_low_res", -1, "Wong AA holes"), ("wong2020", "fig1c_low_res", 1, "Wong AA electrons"), ("wong2020", "fig1c_high_res", -1, "Wong AA holes, fine map"),
           ("oh2021", "fig1c", -1, "Oh AA holes"), ("oh2021", "fig1c", 1, "Oh AA electrons"),
           ("wong2020", "fig3a", -1, "Wong AB holes (device B)"), ("wong2020", "fig3a", 1, "Wong AB electrons (device B)"), ("choi2021natphys", "fig4a", -1, "Choi AB holes"), ("choi2021natphys", "fig4a", 1, "Choi AB electrons")]
BR = np.array([GROUP[n] == "branches" for n in NAMES]); FAR, FAR_S = np.array([42. if n == "gap0" else -42. for n in NAMES]), 3.     # a theory peak that left the 40 meV window: "beyond 40 meV"
SETS = {"all": np.ones(len(NAMES), bool), **{g: np.array([GROUP[n] == g for n in NAMES]) for g in ("windows", "contrast", "branches")}}


def chi2(x, sx, T, sT, bias, mode, use):
    """Misfit of a real sample (x, sx) to every theory point (T, sT). mode 'systematic': the solver bias only widens the error. mode 'corrected': the bias is first
    subtracted from the theory (assuming it is the same over the grid) and half of it stays as error."""
    T = np.where(np.isnan(T) & BR, FAR, T); sT = np.where(np.isnan(sT) | (abs(T) == 42.), FAR_S, sT); b = np.nan_to_num(bias)
    t, s2 = (T, sx ** 2 + sT ** 2 + b ** 2) if mode == "systematic" else (T - b, sx ** 2 + sT ** 2 + (b / 2) ** 2)
    k = use & np.isfinite(x); P = (x - t) / np.sqrt(s2); return (P[:, k] ** 2).sum(1), int(k.sum()), P


def region(c, IX, d=3.53):
    """Grid points within d of the smallest chi2 (3.53: 68 % for three parameters, if the errors were Gaussian)."""
    k = c <= c.min() + d; return {p: (min(r[p] for r, q in zip(IX, k) if q), max(r[p] for r, q in zip(IX, k) if q)) for p in ("theta", "eps", "w0w1")}, int(k.sum())


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True, linewidth=250); IX = t3.theory_index(); fmt = lambda v: " ".join("%7.2f" % q for q in v)
    TF = [t3.theory_features(t3.load_theory(r["name"])) for r in IX]; T, sT = np.array([q[0] for q in TF]), np.array([q[1] for q in TF])
    Q = {(k, s): t3.theory_features(t3.qmc_cascade(k), s) for k in (2, 3) for s in (1, -1)}
    print("features:           ", " ".join("%7s" % n[:3] + n[-1] for n in NAMES))

    # ---- step 1b: solver bias per feature = IPT at the parameters of the QMC reference (mean of the two neighbouring grid points) minus QMC
    nb = [i for i, r in enumerate(IX) if r["eps"] == 6 and r["w0w1"] == .8 and r["theta"] in (1.04, 1.06)]; ipt0 = np.nanmean(T[nb], 0); q2, s2 = Q[2, 1][:2]
    bias = ipt0 - q2; sb = np.sqrt(s2 ** 2 + np.nanmean(sT[nb], 0) ** 2 + (np.nanmax(T[nb], 0) - np.nanmin(T[nb], 0)) ** 2 / 4)
    print("QMC, no strain      ", fmt(q2)); print("IPT, same parameters", fmt(ipt0)); print("bias IPT - QMC      ", fmt(bias)); print("its error           ", fmt(sb))
    print("QMC 0.15 % strain, electron side", fmt(Q[3, 1][0])); print("QMC 0.15 % strain, hole side    ", fmt(Q[3, -1][0]))
    # what the bias costs in parameters: the IPT grid point whose features are closest to the QMC reference (QMC read as if it were a sample)
    cq, n, _ = chi2(q2, s2, T, sT, 0 * bias, "systematic", SETS["all"]); o = np.argsort(cq)[:5]
    print("QMC read as a sample on the IPT grid (truth 1.05/6/0.8): " + "; ".join("%.2f/%g/%.1f chi2 %.0f" % (IX[i]["theta"], IX[i]["eps"], IX[i]["w0w1"], cq[i]) for i in o), f"({n} features)")
    qmc_as_sample = {g: (lambda c: dict(best=[IX[int(c.argmin())][p] for p in ("theta", "eps", "w0w1")], chi2=float(c.min())))(chi2(q2, s2, T, sT, 0 * bias, "systematic", SETS[g])[0]) for g in SETS}
    print("   by group:", {g: v["best"] for g, v in qmc_as_sample.items()})

    # ---- which features can drive a fit: how much each one moves over the grid, per parameter, in units of its error
    P = {p: np.array([r[p] for r in IX]) for p in ("theta", "eps", "w0w1")}; Tf = np.where(np.isnan(T) & BR, FAR, T); sens = {}
    for p in P:
        full = (P["w0w1"] == .8) if p != "w0w1" else np.isin(P["eps"], (4, 6, 8, 10))        # the grid is complete in theta x eps only at w0/w1 = 0.8
        others = [q for q in P if q != p]; d = []
        for key in {tuple(P[q][i] for q in others) for i in np.where(full)[0]}:
            k = full & np.all([P[q] == v for q, v in zip(others, key)], 0)
            if k.sum() > 1: d.append(Tf[k][P[p][k].argmax()] - Tf[k][P[p][k].argmin()])
        sens[p] = np.mean(d, 0); print(f"change over the whole range of {p:6s}", fmt(sens[p]), "| in errors:", fmt(sens[p] / np.sqrt(np.nanmean(sT, 0) ** 2 + t3.floor() ** 2)))
    print("solver bias, in the same units of error:                         ", fmt(bias / np.sqrt(np.nanmean(sT, 0) ** 2 + t3.floor() ** 2)))

    # ---- step 2: real samples, blind
    out = dict(names=NAMES, bias=bias.tolist(), bias_err=sb.tolist(), qmc=q2.tolist(), ipt_at_qmc=ipt0.tolist(), qmc_strain=dict(electrons=Q[3, 1][0].tolist(), holes=Q[3, -1][0].tolist()),
               sensitivity={p: v.tolist() for p, v in sens.items()}, qmc_as_sample=qmc_as_sample, samples={}, theory=dict(index=[[r["theta"], r["eps"], r["w0w1"]] for r in IX], T=Tf.tolist()))
    X = {}
    for ds, pan, side, label in SAMPLES:
        x, sx, ok = t3.real_features(ds, pan, side); x = x.copy()
        for k in t3.SECTORS:                                   # a window with almost no reset has no edges: its onset and reset are not used
            if x[NAMES.index(f"contrast{k}")] < .1: x[NAMES.index(f"onset{k}")] = x[NAMES.index(f"reset{k}")] = np.nan
        X[label] = (x, sx); rec = dict(x=x.tolist(), err=sx.tolist(), fits={}); print(f"\n{label:28s}", fmt(x)); print(" " * 22 + "error ", fmt(sx))
        for mode in ("systematic", "corrected"):
            for g, use in SETS.items():
                c, n, Pl = chi2(x, sx, T, sT, bias, mode, use)
                if n == 0: continue
                i = int(c.argmin()); reg, m = region(c, IX); rec["fits"][f"{mode}/{g}"] = dict(best=[IX[i][p] for p in ("theta", "eps", "w0w1")], chi2=float(c[i]), n=n, region=reg, n_region=m, chi2_all=c.tolist(), pulls=Pl[i].tolist())
                print(f"   {mode:10s} {g:8s}: best {IX[i]['theta']:.2f}/{IX[i]['eps']:g}/{IX[i]['w0w1']:.1f}  chi2 {c[i]:7.1f} on {n:2d} features | within 68 %: {m:2d} of 86 points, theta {reg['theta']}, eps {reg['eps']}, w0/w1 {reg['w0w1']}" +
                      (" | pulls " + fmt(Pl[i]) if g == "all" else ""))
        for qn, (qx, qs, _) in (("QMC no strain", Q[2, 1]), ("QMC 0.15 % strain, electron side", Q[3, 1]), ("QMC 0.15 % strain, hole side", Q[3, -1])):     # the accurate solver needs no bias term
            pl = (x - qx) / np.sqrt(sx ** 2 + qs ** 2); k = np.isfinite(pl); rec["fits"][qn] = dict(chi2=float((pl[k] ** 2).sum()), n=int(k.sum()), pulls=pl.tolist(), by_group={g: float((pl[k & u] ** 2).sum()) for g, u in SETS.items()})
            print(f"   against {qn:33s}: chi2 {(pl[k] ** 2).sum():7.1f} on {k.sum():2d} | " + ", ".join(f"{g} {(pl[k & u] ** 2).sum():.0f}/{(k & u).sum()}" for g, u in SETS.items() if g != "all"))
        out["samples"][label] = rec

    # ---- step 3: the same device twice. Differences in units of the combined error; the two Wong maps of the same spot calibrate what "the same" means
    print("\nDifferences between measurements, (a - b) / error:")
    out["pairs"] = {}
    for a, b in (("Wong AA holes", "Wong AA holes, fine map"), ("Wong AA holes", "Oh AA holes"), ("Wong AA electrons", "Oh AA electrons"), ("Wong AA holes", "Wong AA electrons"), ("Oh AA holes", "Oh AA electrons"), ("Wong AA holes", "Choi AB holes")):
        d = X[a][0] - X[b][0]; p = d / np.sqrt(X[a][1] ** 2 + X[b][1] ** 2); k = np.isfinite(p)
        out["pairs"][f"{a} | {b}"] = dict(diff=d.tolist(), pull=p.tolist(), chi2=float((p[k] ** 2).sum()), n=int(k.sum()), chi2_by_group={g: [float((p[k & u] ** 2).sum()), int((k & u).sum())] for g, u in SETS.items()})
        print(f"   {a} - {b}: chi2 {(p[k] ** 2).sum():.0f} on {k.sum()} | " + ", ".join(f"{g} {(p[k & u] ** 2).sum():.0f}/{(k & u).sum()}" for g, u in SETS.items() if g != "all")); print("      diff", fmt(d)); print("      pull", fmt(p))
    json.dump(out, open(t3.OUT / "t3_features.json", "w"))

    # ---- figures
    R = [("QMC reference, no strain", t3.view(t3.qmc_cascade(2))), ("QMC reference, 0.15 % strain", t3.view(t3.qmc_cascade(3))), ("IPT 1.06 / 6 / 0.8", t3.view(t3.load_theory("th1.06_xi10_eps6"))),
         ("Wong 2020, AA", t3.real_view("wong2020", "fig1c_low_res")), ("Oh 2021, AA", t3.real_view("oh2021", "fig1c"))]
    f, ax = plt.subplots(2, len(R), figsize=(3.6 * len(R), 7.5), gridspec_kw=dict(height_ratios=(2.2, 1)))
    for a, (t, M) in zip(ax.T, R):
        k = abs(t3.E) <= 40; N = t3.norm(M)[k]; a[0].imshow(N.T, origin="lower", aspect="auto", extent=(-40, 40, -3.95, 3.95), vmin=0, vmax=np.nanpercentile(N, 99), cmap="magma"); a[0].set_title(t, fontsize=10)
        a[0].set_xlabel("energy or bias (mV)"); a[0].set_ylabel("electrons per moire cell"); a[1].plot(t3.NU, np.nanmean(N[abs(t3.E[k]) <= 4], 0), "k"); a[1].set_xlabel("electrons per moire cell"); a[1].set_ylabel("conductance within 4 mV of zero"); a[1].set_xticks(range(-4, 5)); a[1].grid(alpha=.3); a[1].set_ylim(0)
    plt.tight_layout(); plt.savefig(HERE / "t3_maps.png", dpi=75); plt.close()

    show = ["gap0", "branch1", "branch2", "reset0", "reset1", "reset2", "onset0", "onset1", "onset2", "contrast0", "contrast1", "contrast2"]; f, ax = plt.subplots(1, 4, figsize=(16, 4.6))
    blocks = [("branch energies (meV)", ["gap0", "branch1", "branch2", "branch3"]), ("reset: where the peak leaves E_F (filling from the integer)", ["reset0", "reset1", "reset2"]),
              ("onset: where the peak reaches E_F (filling from the integer)", ["onset0", "onset1", "onset2"]), ("contrast of the reset (1 = complete)", ["contrast0", "contrast1", "contrast2"])]
    col = {"Wong AA holes": "C0", "Wong AA electrons": "C9", "Oh AA holes": "C3", "Oh AA electrons": "C1"}
    for a, (title, ns) in zip(ax, blocks):
        for j, n in enumerate(ns):
            i = NAMES.index(n); a.bar(j, np.nanmax(Tf[:, i]) - np.nanmin(Tf[:, i]), bottom=np.nanmin(Tf[:, i]), width=.8, color="0.85", label="IPT, all 86 points" if j == 0 else None)
            a.errorbar(j - .3, ipt0[i], np.nanmean(sT[nb], 0)[i], fmt="s", color="0.4", label="IPT at the QMC parameters" if j == 0 else None); a.errorbar(j - .18, q2[i], s2[i], fmt="D", color="k", label="QMC reference" if j == 0 else None)
            for m, (lab, c) in enumerate(col.items()):
                x, sx = X[lab]
                if np.isfinite(x[i]): a.errorbar(j + .02 + .11 * m, x[i], sx[i], fmt="o", color=c, label=lab if j == 0 else None)
        a.set_xticks(range(len(ns))); a.set_xticklabels(ns); a.set_title(title, fontsize=9); a.grid(alpha=.3, axis="y")
    ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(HERE / "t3_features.png", dpi=80)
