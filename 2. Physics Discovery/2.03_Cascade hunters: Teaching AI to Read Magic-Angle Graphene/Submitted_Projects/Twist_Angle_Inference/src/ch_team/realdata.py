"""D - real samples, solver, repo.  OWNER: D.  Nobody else edits this file.

Task 3 is judged on the argument, not the numbers. The four things the organisers say they
look for, so build the writeup around them:
  1. which cascade features drive the fit (B's parts dict);
  2. consistency - the organisers pair Wong 2020 and Oh 2021 as one device, but Oh's Methods says
     its Device B is Wong's Device A; the bundled oh2021/fig1c is Oh Device A, a different stack;
  3. solver bias - IPT narrows the pinned windows and moves the resets earlier, so check
     against theory/qmc before reading eps off any fit;
  4. the fit reproduces from the spectra alone (hence the public repo).

Fit blind. twist_angle_deg in each experiment meta.json is the *check*, never an input.

Datasets: wong2020, oh2021, choi2021natphys, hu2025, zhang2026, xiao2026 (quantum twisting
microscope), yu2022 (local compressibility). The last two are a different observable - say so
rather than forcing them through the same pipeline. hu2025 is too (optical reflectance of a WSe2
sensor; its own meta says "This is NOT dI/dV") - see D-036.

Vocabulary (plain English):
  pinned window  a range of filling nu where the strongest peak of the spectrum sits at zero
                 energy (|w| < thr meV, searched inside |w| <= 60 meV). Rule copied from the
                 organisers' tbg-ipt/checks/lorenzo_compare.py.
  reset          the filling where a pinned window ends and the peak jumps away from zero.
  verdict        studio-kit-spectro: supported / provisional / refused, with refused split into
                 biased (the model is wrong) and imprecise (the data are too noisy).
"""
import copy
import math
from functools import lru_cache

import numpy as np
import cascade_hunters as ch

SAME_DEVICE = ("wong2020", "oh2021")     # organisers' premise; NOT the same stack (see DEVICE_A)
DIFFERENT_OBSERVABLE = ("xiao2026", "yu2022", "hu2025")
FITTED = ("wong2020", "oh2021", "choi2021natphys", "zhang2026")

REFUSED = {
    "xiao2026": "quantum twisting microscope (QTM), three panel kinds, none a local dI/dV(V_b, V_g) "
                "map: Fig. 3a/3b = dI/dV vs tunnelling momentum (probe rotation) and bias at fixed "
                "filling; Fig. 4a/4b = dI/dV vs bias and gate at one fixed momentum (flat-band region / "
                "Gamma), filling per pixel in nu_2d (strong shear), i.e. momentum-resolved A(k, w), not "
                "the momentum-averaged local A_loc the IPT grid gives; mu_*.npz = 1D chemical potential "
                "mu(nu) (compressibility), a different observable",
    "yu2022": "scanning single-electron transistor: local compressibility dmu/dn, not dI/dV",
    "hu2025": "optical reflectance contrast dR/R0 of a WSe2 exciton sensor vs photon energy; "
              "a compressibility proxy, not dI/dV (its meta.json says so)",
}

# Both papers call their sample "Device A", but they are DIFFERENT stacks. Oh 2021 Methods
# (arXiv:2109.13944): "Device B is Device A from Ref. 20 [Wong 2020]". So the bundled oh2021/fig1c
# is Oh Device A (1.13 deg, 0.4 % heterostrain), while Wong Device A (1.06 deg, 0.1 % strain per
# Oh 2021) is Oh Device B, which the bundle does not convert. The wong2020 low_res vs high_res pair
# is therefore our only true intra-device control; wong vs oh is a cross-device comparison.
# Angle / V per nu / T / Oh strain are read from panel_meta (checked 2026-12-15); Wong's 0.1 % is
# from Oh 2021, not the bundle (wong2020 meta.json states no strain). Angles are post-fit checks only.
DEVICE_A_CITATION = ('Oh et al. 2021, Methods (arXiv:2109.13944): "Device B is Device A from Ref. 20" '
                     "(Ref. 20 = Wong et al. 2020)")
DEVICE_A = {
    "wong2020": dict(panel="fig1c_low_res", reported_theta_deg=1.06, V_per_nu=9.48, T_K=6.0,
                     heterostrain_percent=0.1, heterostrain_source="Oh 2021 (its Device B)",
                     same_stack_as="oh2021 Device B (not in the bundle)"),
    "oh2021": dict(panel="fig1c", reported_theta_deg=1.13, V_per_nu=12.12, T_K=0.25,
                   heterostrain_percent=0.4, heterostrain_source="oh2021 panel_meta",
                   same_stack_as=None),
}
# Owner C's real-data list (wong2020, oh2021, choi2021natphys, zhang2026) matches FITTED, and C
# also leaves hu2025 / xiao2026 / yu2022 out - agreed independently (D-036).

CAVEATS = {
    "all": ["IPT grid is at T = 11.6 K; the real STM data were taken at 0.2-6 K (more thermal "
            "smearing in theory than in experiment).",
            "IPT has no strain and only the symmetric (unordered) phase. QMC shows 0.15 % strain "
            "shrinks the pinned windows much like IPT's own bias does (strain_control in qmc_bias), "
            "so a narrow-window fit cannot tell strain from solver bias.",
            "The IPT grid fixes the gate distance at xi = 10 nm; xi and eps both set the screened "
            "interaction, so a different real gate distance is absorbed into eps.",
            "IPT spectra are exactly particle-hole symmetric (A(w, -nu) = A(-w, nu)); real devices "
            "are not, so electron- and hole-side panels of one device can fit differently."],
    "wong2020": ["Fig. 1 (Device A, reported 1.06 deg) and Fig. 3 (Device B, 1.05 deg, 0.2 % "
                 "heterostrain) are different devices."],
    "oh2021": ["Reported 1.13 deg is outside the shipped IPT grid (1.00-1.10 deg) and params.py refuses "
               "to build solver inputs there; 0.4 % heterostrain. D-040 adds off-grid 11.6 K sweeps at "
               "1.12/1.14/1.16 deg (eps 6, 8) from validated Calugaru table rows to bracket it.",
               "Not the same stack as wong2020 Fig. 1: Oh 2021 Methods (arXiv:2109.13944) says "
               "'Device B is Device A from Ref. 20 [Wong 2020]', so the bundled fig1c is Oh Device A "
               "(1.13 deg, 0.4 % strain) and Wong Device A (1.06 deg, 0.1 %) is Oh Device B, not "
               "converted in the bundle. wong vs oh is cross-device, not a same-device check.",
               "dI/dV is in arbitrary units (~30x below the paper's nS scale)."],
    "choi2021natphys": ["Fig. 4a is measured on an AB site, not the AA site where the flat-band "
                        "f weight (and the IPT local spectrum) is concentrated.",
                        "TBG on a WSe2 substrate (proximity spin-orbit coupling); IPT has none.",
                        "T = 0.4 K, far below the 11.6 K grid.",
                        "Graphite gate (distance not given in the metadata): if the screening length "
                        "is shorter than the grid's xi = 10 nm, the fitted eps shifts to absorb it.",
                        "dI/dV is the lock-in Y channel (reference phase not set; Y correlates 0.76 "
                        "with numerical dI/dV, X 0.49); the phase choice affects the background."],
    "zhang2026": ["Planar tunnelling through hBN: spatially averaged over the whole sample, not "
                  "an STM point spectrum on an AA site.",
                  "A +-22 mV phonon-assisted tunnelling gap dominates the spectrum around V_b = 0, "
                  "exactly where pinning is read.",
                  "Filling depends on bias (nu_2d; bias-electrode capacitance, -0.012 nu per mV). "
                  "The 1D gate axis passed to the fit drops this shear."],
}

# ----------------------------------------------------------------------------- QMC reference
QMC_REF = "cascade_plot_2"
QMC_POINT = dict(theta=1.05, eps=6.0, w0w1=0.8, T_K=11.6, strain=0.0)
IPT_TWINS = ("th1.04_xi10_eps6", "th1.06_xi10_eps6")   # bracket QMC #2's parameters (D-036)
EPS_GRID = (4, 5, 6, 7, 8, 9, 10)
THETAS = ("1.04", "1.06")
INTERVALS = (0, 1, 2)          # windows inside nu in (0,1), (1,2), (2,3); used for the bias
EDGE_INTERVAL = 3              # nu in (3,4): IPT grid stops at nu_max = 3.8-4.0, reset censored
SINGLE_POINT_NOTE = ("eps_bias is a single-point calibration at (theta ~ 1.05 deg, eps = 6, "
                     "w0/w1 = 0.8, T = 11.6 K, no strain). Applying it to other samples assumes "
                     "the IPT-vs-QMC gap is the same there; that is untested.")

NOT_COMPARABLE = {
    "cascade_plot_1": "different model (8-band, Madrid group), T = 5.8 K",
    "cascade_plot_3": "0.15 % strain with relaxation; IPT grid has no strain",
    "cascade_plot_4/aw_tot_G": "momentum-resolved (Gamma point), 0.15 % strain; not local A",
    "cascade_plot_4/aw_tot_K": "momentum-resolved (K point), 0.15 % strain; not local A",
    "cascade_plot_5": "ordered phase (K-IVC / VP) at 5.8 K; IPT is symmetric phase only",
    "cascade_plot_6": "T = 46.4 K, no peak pinning at all; IPT grid is at 11.6 K",
    "temperature_plot_1": "A(w, T) at fixed nu = -2, not a filling sweep",
    "temperature_plot_2": "A(w, T) at fixed nu = -1.5, not a filling sweep",
    "temperature_plot_3": "A(w, T) at fixed nu = 0, not a filling sweep",
}


def pinned_windows(nu, w, A, thr=4.0, wsearch=60.0):
    """Pinned windows of a spectrum A (n_nu, n_w), nu sorted ascending.

    Each window: dict(start, reset, width, censored). Edges are put halfway between the last
    pinned and the first unpinned point, so grids of different spacing compare fairly (IPT has
    steps of 0.1, QMC #2 of 0.025). censored=True when the window runs into the end of the grid,
    so its reset is unknown.
    """
    nu, w, A = np.asarray(nu, float), np.asarray(w, float), np.asarray(A, float)
    sel = np.abs(w) <= wsearch
    pin = np.abs(w[sel][np.argmax(A[:, sel], axis=1)]) < thr
    out, i, n = [], 0, len(nu)
    while i < n:
        if not pin[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and pin[j + 1]:
            j += 1
        start = nu[i] if i == 0 else 0.5 * (nu[i - 1] + nu[i])
        censored = j == n - 1
        reset = nu[j] if censored else 0.5 * (nu[j] + nu[j + 1])
        out.append(dict(start=float(start), reset=float(reset), width=float(reset - start),
                        censored=bool(censored)))
        i = j + 1
    return out


def by_interval(windows):
    """Window per integer interval k (nu in (k, k+1)).

    Fragments in one interval are combined by SUMMING their widths (pinned filling only); the
    unpinned gap between fragments is not counted. start/reset are the outermost edges, so
    reset - start >= width when n_fragments > 1.
    """
    out = {}
    for win in windows:
        k = int(math.floor(0.5 * (win["start"] + win["reset"])))
        win = dict(win, n_fragments=1)
        if k in out:
            o = out[k]
            win = dict(start=min(o["start"], win["start"]), reset=max(o["reset"], win["reset"]),
                       width=o["width"] + win["width"], censored=o["censored"] or win["censored"],
                       n_fragments=o["n_fragments"] + 1)
        out[k] = win
    return out


def _load_qmc_file(folder):
    """(nu, w, A) of a theory/qmc aw_tot.dat, nu sorted ascending with A rows carried along.

    The file is row-major in (occupation, w). cascade_plot_2 has two out-of-order occupation rows
    (indices 135 and 188), so sorting nu alone (np.unique) would silently pair them with the
    wrong spectra.
    """
    d = np.loadtxt(ch.data_dir() / "theory/qmc" / folder / "aw_tot.dat")
    w = np.unique(d[:, 1])
    n_w = len(w)
    assert len(d) % n_w == 0, f"{folder}: rows do not tile the w grid"
    n_nu = len(d) // n_w
    occ = d[:, 0].reshape(n_nu, n_w)
    assert np.all(occ == occ[:, :1]), f"{folder}: occupation not constant within a row"
    assert np.allclose(d[:, 1].reshape(n_nu, n_w), w), f"{folder}: w grid differs between rows"
    row_nus = occ[:, 0]
    A = d[:, 2].reshape(n_nu, n_w)
    order = np.argsort(row_nus, kind="stable")
    return row_nus[order] - 12.0, w, A[order]          # file stores occupation = nu + 12


@lru_cache(None)
def _qmc():
    """QMC #2 as (nu, w, A) for nu >= 0, and the nu < 0 side mirrored onto nu >= 0."""
    nu, w, A = _load_qmc_file(QMC_REF)
    pos, neg = nu >= 0, nu <= 0
    return ((nu[pos], w, A[pos]),
            (-nu[neg][::-1], -w[::-1], A[neg][::-1, ::-1]))   # A(w, -nu) = A(-w, nu)


@lru_cache(None)
def _ipt(name):
    """IPT cascade, nu >= 0, total spectrum = A_f + A_c (the 12 orbitals, as in lorenzo_compare)."""
    c = ch.load_theory(name, mirror=False)
    return c.nu, c.w, c.Af + c.Ac


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _summary(spectra, thr):
    """Mean width / reset per interval over several spectra (e.g. QMC +/- side, or two thetas)."""
    wins = [by_interval(pinned_windows(*s, thr=thr)) for s in spectra]
    res = {}
    for k in INTERVALS + (EDGE_INTERVAL,):
        got = [wi[k] for wi in wins if k in wi]
        res[k] = dict(width=_mean([g["width"] for g in got]),
                      reset=_mean([None if g["censored"] else g["reset"] for g in got]),
                      n=len(got), censored=any(g["censored"] for g in got))
    return res, wins


def _eps_censoring(target_width, curve):
    """How a target width falls outside IPT's width(eps) curve, without assuming monotonicity.

    The curve peaks inside the grid (eps = 9: 0.483, eps = 10: 0.467), so "censored at eps = 10,
    bias >= +4" or "+3" would both be wrong: no eps on the grid reaches the target and the curve
    gives no sign that larger eps would. A lower bound is only reported when the extreme width
    sits at the grid edge (the curve is still heading towards the target there).
    """
    eps = np.array(sorted(curve), float)
    W = np.array([curve[e] for e in sorted(curve)])
    above = target_width > W.max()
    i_ext = int(np.argmax(W) if above else np.argmin(W))
    i_edge = len(eps) - 1 if above else 0
    return dict(unachievable_on_grid=True, max_ipt_width=float(W.max()), min_ipt_width=float(W.min()),
                eps_at_extreme_width=float(eps[i_ext]), censored_at_eps=float(eps[i_edge]),
                monotone_to_edge=i_ext == i_edge,
                eps_bias_lower_bound=(float(eps[i_edge]) - QMC_POINT["eps"] if i_ext == i_edge else None))


def _eps_map(target_width, curve):
    """eps whose IPT mean window width matches target_width; (None, censoring info) if no grid eps does."""
    eps = np.array(sorted(curve), float)
    W = np.array([curve[e] for e in sorted(curve)])
    if target_width > W.max() or target_width < W.min():
        return None, _eps_censoring(target_width, curve)
    # nearest crossing by linear interpolation between neighbouring grid eps
    best = None
    for a, b, wa, wb in zip(eps[:-1], eps[1:], W[:-1], W[1:]):
        if min(wa, wb) <= target_width <= max(wa, wb):
            e = a if wa == wb else a + (target_width - wa) * (b - a) / (wb - wa)
            if best is None or abs(e - QMC_POINT["eps"]) < abs(best - QMC_POINT["eps"]):
                best = float(e)
    return best, None


def _bias_at(thr):
    qmc_pos, qmc_neg = _qmc()
    qsum, qwins = _summary([qmc_pos, qmc_neg], thr)
    isum, _ = _summary([_ipt(n) for n in IPT_TWINS], thr)

    def d(key):
        return {k: (None if isum[k][key] is None or qsum[k][key] is None
                    else round(isum[k][key] - qsum[k][key], 4)) for k in INTERVALS}

    # IPT mean window width (intervals 0-2) as a function of eps, averaged over both thetas
    curve, reset_curve = {}, {}
    for e in EPS_GRID:
        s, _ = _summary([_ipt(f"th{t}_xi10_eps{e}") for t in THETAS], thr)
        curve[e] = _mean([s[k]["width"] for k in INTERVALS])
        reset_curve[e] = _mean([s[k]["reset"] for k in INTERVALS])
    q_width = _mean([qsum[k]["width"] for k in INTERVALS])
    eps_equiv, cens = _eps_map(q_width, curve)
    cens = cens or dict(unachievable_on_grid=False, max_ipt_width=float(max(curve.values())),
                        min_ipt_width=float(min(curve.values())), eps_at_extreme_width=None,
                        censored_at_eps=None, monotone_to_edge=None, eps_bias_lower_bound=None)

    # imprecision: redo the mapping for each QMC side separately
    side_eps = []
    for wi in qwins:
        side_eps.append(_eps_map(_mean([wi[k]["width"] for k in INTERVALS if k in wi]), curve)[0])
    sigma = (float(np.std(side_eps)) if eps_equiv is not None and None not in side_eps else None)

    slope = float(np.polyfit(list(reset_curve), list(reset_curve.values()), 1)[0])
    return dict(
        threshold_meV=thr,
        windows=dict(qmc_pos=qwins[0], qmc_neg=qwins[1],
                     ipt={n: by_interval(pinned_windows(*_ipt(n), thr=thr)) for n in IPT_TWINS}),
        qmc=qsum, ipt=isum,
        delta_width=d("width"), delta_reset=d("reset"),
        qmc_side_gap_width={k: (None if not (k in qwins[0] and k in qwins[1]) else
                                round(qwins[0][k]["width"] - qwins[1][k]["width"], 4))
                            for k in INTERVALS},
        ipt_width_vs_eps={e: round(v, 4) for e, v in curve.items()},
        ipt_reset_vs_eps={e: round(v, 4) for e, v in reset_curve.items()},
        reset_slope_per_eps=round(slope, 5),
        qmc_mean_width=round(q_width, 4),
        eps_equiv=eps_equiv,
        eps_bias=None if eps_equiv is None else round(eps_equiv - QMC_POINT["eps"], 3),
        eps_bias_sigma=sigma,
        censored=eps_equiv is None,
        **cens,
    )


STRAIN_REF = "cascade_plot_3"       # same THF model, 11.6 K, symmetric phase; 0.15 % relaxed strain


def strain_control(thr=4.0):
    """QMC #3 (0.15 % strain) minus QMC #2 (no strain): pinned widths / resets per interval, nu >= 0.

    Both are CT-QMC at 11.6 K in the symmetric phase; only strain differs (theory/qmc/README.md;
    the README does not restate theta/eps for #3, we assume the same THF point). If strain shrinks
    the windows by an amount similar to IPT's bias, a narrow-window real-data fit cannot separate
    "strained device" from "IPT solver bias".
    """
    out = {}
    for tag, folder in (("unstrained", QMC_REF), ("strained", STRAIN_REF)):
        nu, w, A = _load_qmc_file(folder)
        pos = nu >= 0
        out[tag] = by_interval(pinned_windows(nu[pos], w, A[pos], thr=thr))
    u, s = out["unstrained"], out["strained"]
    dw = {k: (round(s[k]["width"] - u[k]["width"], 4) if k in u and k in s else None) for k in INTERVALS}
    dr = {k: (round(s[k]["reset"] - u[k]["reset"], 4) if k in u and k in s else None) for k in INTERVALS}
    return dict(threshold_meV=thr, reference=f"theory/qmc/{STRAIN_REF} vs {QMC_REF}", strain_percent=0.15,
                width_unstrained={k: u[k]["width"] for k in INTERVALS if k in u},
                width_strained={k: s[k]["width"] for k in INTERVALS if k in s},
                delta_width_strain=dw, delta_reset_strain=dr)


@lru_cache(None)
def qmc_baseline_check():
    """Score QMC #2 as if it were an experiment through the kit's Baseline (nominal axis, no noise).

    QMC #2's total A is rendered as the f channel (Baseline candidates are f-only renders, r_cf = 0)
    on Baseline's own bias/filling grid. Shows where an IPT grid matcher puts a QMC-like spectrum:
    which eps it picks, how the true-eps IPT twins rank, and how close the best w0/w1 slices are.
    Slow (renders all 86 candidates, ~10 s); not called by qmc_bias().
    """
    from cascade_hunters._pseudoexp import Grid, TheoryCascade, make_pseudo, nuisance_off
    from cascade_hunters.baseline import DV, Baseline
    nu, w, A = _load_qmc_file(QMC_REF)
    base = Baseline()
    pe = make_pseudo(TheoryCascade(w, nu, A, np.zeros_like(A), {}), nuisance_off(),
                     Grid(base.bias, DV * base.nu_fine), max_nu_gap=0.151, clip_gate=False, noise=False)
    sc = base.scores(pe["didv"], pe["gate"])
    ranked = sorted(sc, key=sc.get, reverse=True)
    row = {r["name"]: r for r in base.index}
    best_by_w = {}
    for n in ranked:
        best_by_w.setdefault(row[n]["w0w1"], dict(cascade=n, score=round(sc[n], 4)))
    top = row[ranked[0]]
    return dict(best=dict(cascade=ranked[0], theta=top["theta"], eps=top["eps"], w0w1=top["w0w1"],
                          score=round(sc[ranked[0]], 4)),
                true_point=dict(QMC_POINT),
                twin_ranks={n: dict(rank=ranked.index(n) + 1, score=round(sc[n], 4)) for n in IPT_TWINS},
                n_candidates=len(ranked), best_by_w0w1=best_by_w,
                scores={n: dict(score=round(sc[n], 4), rank=i + 1, theta=row[n]["theta"], eps=row[n]["eps"],
                                w0w1=row[n]["w0w1"]) for i, n in enumerate(ranked)},
                note="QMC A_tot rendered as the f channel; Baseline candidates are f-only.")


def qmc_bias(thresholds=(3.0, 4.0, 5.0), primary=4.0):
    """Compare IPT against CT-QMC on the one like-for-like reference (cascade_plot_2).

    What it measures, at the QMC #2 point (theta ~ 1.05, eps = 6, w0/w1 = 0.8, 11.6 K):
      * pinned windows and resets of QMC #2, from the nu > 0 side and the mirrored nu < 0 side
        (the gap between the two sides is our handle on *imprecision*);
      * the same on the two IPT grid neighbours th1.04/th1.06 at eps = 6 (they agree to one grid
        step, so the solver was not re-run: D-036);
      * delta_width, delta_reset = IPT minus QMC, per interval k (nu in (k, k+1)), k = 0, 1, 2.
        The k = 3 window is reported but excluded: the IPT grid ends at nu = 3.8-4.0;
      * eps_equiv: the eps at which IPT's mean window width equals QMC's. eps_bias = eps_equiv - 6
        is how far an IPT fit would misread eps if nature looked like QMC (*biased*, not noisy).
        If QMC's windows are wider than IPT's at every grid eps, the result is censored:
        eps_equiv = None, unachievable_on_grid = True, max_ipt_width = the widest IPT window on
        the grid. IPT's width(eps) is NOT monotonic (it peaks at eps = 9), so
        eps_bias_lower_bound is only given when the widest window sits at the grid edge; at
        the primary threshold it does not, and the bound is None (no finite eps is implied).
      * reset_slope_per_eps: how much IPT's resets move per unit eps. Near zero means no eps can
        reproduce QMC's resets - that part of the bias cannot be absorbed into eps at all.

    Sign convention: eps_corrected = eps_fit - eps_bias (see correct_eps).

    SCOPE: eps_bias is a single-point calibration at (theta ~ 1.05 deg, eps = 6, w0/w1 = 0.8,
    T = 11.6 K, no strain). Applying it to other samples assumes the IPT-vs-QMC gap is the same
    there; that is untested. The returned dict repeats this under 'scope'.

    Returns a plain dict (interfaces.py untouched). Per D-017 it is for real data (task 3) only.
    """
    runs = {float(t): _bias_at(float(t)) for t in thresholds}
    main = runs[float(primary)]
    return dict(
        reference=f"theory/qmc/{QMC_REF}", reference_point=dict(QMC_POINT),
        ipt_points=list(IPT_TWINS), rule="peak of A_f+A_c within |w|<=60 meV lies within thr of 0",
        **{k: main[k] for k in ("threshold_meV", "windows", "delta_width", "delta_reset",
                                "qmc_side_gap_width", "ipt_width_vs_eps", "ipt_reset_vs_eps",
                                "reset_slope_per_eps", "qmc_mean_width", "eps_equiv", "eps_bias",
                                "eps_bias_sigma", "censored", "unachievable_on_grid",
                                "max_ipt_width", "eps_at_extreme_width", "censored_at_eps",
                                "monotone_to_edge", "eps_bias_lower_bound")},
        threshold_sensitivity={t: dict(eps_equiv=r["eps_equiv"], eps_bias=r["eps_bias"],
                                       censored=r["censored"],
                                       unachievable_on_grid=r["unachievable_on_grid"],
                                       max_ipt_width=r["max_ipt_width"],
                                       eps_bias_lower_bound=r["eps_bias_lower_bound"],
                                       delta_width=r["delta_width"], delta_reset=r["delta_reset"])
                               for t, r in runs.items()},
        strain_control=strain_control(float(primary)),
        not_comparable=dict(NOT_COMPARABLE),
        scope=SINGLE_POINT_NOTE,
    )


def correct_eps(eps_fit, bias):
    """eps_corrected = eps_fit - eps_bias. None if the bias is censored (no finite correction)."""
    if eps_fit is None or bias.get("eps_bias") is None:
        return None
    return eps_fit - bias["eps_bias"]


# ----------------------------------------------------------------------------- verdicts
EPS_TOL, THETA_TOL = 1.0, 0.02    # the organisers' near-hit tolerances: the scored quantities
EPS_TOL_PAD, THETA_TOL_PAD = EPS_TOL + 1e-4, THETA_TOL + 1e-3   # float-safe comparisons
UNCAL = " (C's sigmas ignored: uncalibrated on real data, D-037)"


@lru_cache(None)
def theta_range(w0w1):
    """(min, max) theta of the shipped IPT grid on one w0/w1 slice (w0/w1 = 0.7 stops at 1.08)."""
    ths = [r["theta"] for r in ch.theory_index() if abs(r["w0w1"] - w0w1) < 1e-6]
    return (min(ths), max(ths)) if ths else (None, None)


GRID_THETA = (1.00, 1.10)


def blind_verdicts(pred, bias, axis_sensitive=None, sigmas_trusted=False):
    """studio-kit-spectro verdict per parameter, from the fit alone (no reported angle, ever).

    eps   : refused/biased if the QMC bias is censored or |eps_bias| >= 1; else refused/imprecise
            if a *trusted* eps_sigma > 1; else provisional (single-point calibration).
    theta : refused/imprecise if a *trusted* theta_sigma > 0.02; otherwise provisional, never
            supported. kind says why: 'boundary-capped' (fit at the edge of its w0/w1 slice of the
            grid), 'axis-sensitive' (free and pinned axes disagree), else 'uncalibrated-sigma'.
            `kinds` lists every reason that applies.
    w0w1  : refused/uncalibrated - no QMC reference at another w0/w1, and a Baseline match of
            QMC #2 puts w0/w1 = 0.8 and 0.9 within ~0.03 in correlation (qmc_baseline_check).

    The authors' angle is compared only in post_fit_check(); it cannot change these verdicts.
    sigmas_trusted=False (always for real data, D-037): C's sigmas have no solver-bias term.
    """
    note = "" if sigmas_trusted else UNCAL
    pending = dict(verdict="pending", kind=None, why="no prediction yet (C.predict)")
    out = {}
    if bias.get("censored") or (bias.get("eps_bias") is not None and abs(bias["eps_bias"]) >= EPS_TOL):
        out["eps"] = dict(verdict="refused", kind="biased",
                          why="IPT pinned windows disagree with CT-QMC beyond the eps tolerance")
    elif pred is None:
        out["eps"] = dict(pending)
    elif sigmas_trusted and pred.eps_sigma is not None and pred.eps_sigma > EPS_TOL:
        out["eps"] = dict(verdict="refused", kind="imprecise", why="eps_sigma > 1")
    else:
        out["eps"] = dict(verdict="provisional", kind=None, why=SINGLE_POINT_NOTE + note)

    if pred is None:
        out["theta"] = dict(pending)
    elif sigmas_trusted and pred.theta_sigma is not None and pred.theta_sigma > THETA_TOL:
        out["theta"] = dict(verdict="refused", kind="imprecise", why="theta_sigma > 0.02 deg")
    else:
        lo, hi = theta_range(pred.w0w1)
        kinds = []
        if lo is not None and (pred.theta <= lo + 1e-6 or pred.theta >= hi - 1e-6):
            kinds.append("boundary-capped")
        if axis_sensitive:
            kinds.append("axis-sensitive")
        if not sigmas_trusted:
            kinds.append("uncalibrated-sigma")
        why = {"boundary-capped": f"theta at the edge of the w0/w1 = {pred.w0w1:g} slice "
                                  f"({lo:.2f}-{hi:.2f} deg)" if lo is not None else "",
               "axis-sensitive": "free and pinned axes land in different tolerance boxes",
               "uncalibrated-sigma": "no calibrated real-data uncertainty" + note}
        out["theta"] = dict(verdict="provisional", kind=kinds[0] if kinds else None, kinds=kinds,
                            why="; ".join(why[k] for k in kinds))

    out["w0w1"] = (dict(pending) if pred is None else
                   dict(verdict="refused", kind="uncalibrated",
                        why="no QMC reference at another w0/w1; Baseline nearly ties 0.8 and 0.9 on QMC #2"))
    return out


def post_fit_check(pred, reported):
    """After the fit: compare fitted theta with the authors' angle. Never feeds blind_verdicts.

    status: 'agrees_within_tol' / 'disagrees' / 'reported_outside_grid' (authors' angle outside
    1.00-1.10 deg, so the grid cannot reproduce it) / 'unavailable' (no fit or no reported angle).
    """
    if pred is None or not isinstance(reported, (int, float)):
        return dict(status="unavailable", reported=reported if isinstance(reported, (int, float)) else None,
                    fitted=None if pred is None else pred.theta, delta=None)
    delta = round(pred.theta - reported, 4)
    if not GRID_THETA[0] - 1e-6 <= reported <= GRID_THETA[1] + 1e-6:
        status = "reported_outside_grid"
    elif abs(delta) <= THETA_TOL_PAD:
        status = "agrees_within_tol"
    else:
        status = "disagrees"
    return dict(status=status, reported=reported, fitted=pred.theta, delta=delta, tol=THETA_TOL)


# ----------------------------------------------------------------------------- real-data fits
# Panels C's inference has been run on (origin/c/inference d6e6046). Others are opt-in via key=.
VALIDATED_PANELS = {
    "wong2020": ("fig1c_low_res", "fig1c_high_res"),
    "oh2021": ("fig1c",),
    "choi2021natphys": ("fig4a",),
    "zhang2026": ("fig1b",),
}
UNVALIDATED_PANELS = {
    "wong2020": ("fig3a", "fig3b"),    # Device B, 0.2 % heterostrain
    "oh2021": ("fig1d",),
}
# Pinned axes: centred on the authors' gate calibration (panel_meta.gate_to_filling), never on
# twist_angle_deg. Wong's calibration was read off figure ticks (~ +-0.5 V), so pinned is not truth.
# The V_cnp tolerance is set in FILLING units and converted per panel: a fixed 0.5 V was 0.05 nu on
# Wong (9.48 V/nu) but 0.39 nu on Choi (1.29 V/nu) and 0.22 nu on Zhang (2.225 V/nu) - looser than
# C's own free-axis bound there, i.e. not pinned at all.
PIN = dict(dv_rel_tol=0.01, vcnp_tol_nu=0.05)


def calibration(panel_meta):
    """(V_cnp [V], V per nu) from panel_meta['gate_to_filling']; handles Zhang's *_at_Vb0 keys."""
    cal = (panel_meta or {}).get("gate_to_filling") or {}
    dv = cal.get("V_per_nu")
    lo = cal.get("V_g_nu_minus4", cal.get("V_g_nu_minus4_at_Vb0"))
    hi = cal.get("V_g_nu_plus4", cal.get("V_g_nu_plus4_at_Vb0"))
    if dv is None and lo is not None and hi is not None:
        dv = (hi - lo) / 8.0
    v0 = cal.get("V_g_cnp", cal.get("V_g_cnp_at_Vb0"))
    if v0 is None and lo is not None and hi is not None:
        v0 = 0.5 * (lo + hi)
    return (None if v0 is None else float(v0)), (None if dv is None else float(dv))


def pin_kwargs(panel_meta):
    """infer() kwargs for the pinned fit of one panel: vcnp_tol [V] = 0.05 nu x that panel's V/nu."""
    _, dv = calibration(panel_meta)
    if dv is None:
        raise ValueError("no gate_to_filling calibration: cannot pin axes")
    return dict(dv_rel_tol=PIN["dv_rel_tol"], vcnp_tol=round(PIN["vcnp_tol_nu"] * dv, 6))


def strip_twist(meta):
    """Deep copy of meta with every twist_angle_deg removed - what the fit is allowed to see."""
    if isinstance(meta, dict):
        return {k: strip_twist(v) for k, v in meta.items() if k != "twist_angle_deg"}
    if isinstance(meta, list):
        return [strip_twist(v) for v in meta]
    return copy.deepcopy(meta)


# Only these panel_meta keys reach the fit. A denylist (strip twist_angle_deg) missed
# zhang2026/fig1b's twist_angle_note ("1.06 +- 0.02 deg ... caption says 1.08 deg").
PANEL_META_ALLOW = ("gate_to_filling", "temperature_K", "field_T", "site", "units", "technique",
                    "lockin", "setpoint")
REQUIRED_ARRAYS = ("bias", "gate", "didv")
MIN_NU_SPAN = 2.0          # a panel covering < 2 units of filling cannot show two resets


def _assert_no_twist(obj, where):
    assert "twist" not in str(obj).lower(), f"twist-angle information leaked into {where}"


def build_pe(name, panel, e=None):
    """Real panel -> pe dict for C. Calibration goes under pe['panel_meta'] (what C's infer reads;
    without it C silently assumes 9.5 V/nu, D-037) and pe['meta']. Only PANEL_META_ALLOW keys are
    forwarded. Raises ValueError for panels that are not a dI/dV(V_b, V_g) map."""
    e = ch.load_experiment(name, panel) if e is None else e
    missing = [k for k in REQUIRED_ARRAYS if k not in e]
    if missing:
        raise ValueError(f"{name}/{panel} is not a dI/dV(V_b, V_g) map: missing {missing} "
                         f"(has {sorted(k for k in e if k not in ('meta', 'panel_meta'))})")
    pe = {k: np.asarray(e[k], float) for k in REQUIRED_ARRAYS + ("current",) if k in e}
    pm = strip_twist({k: v for k, v in e["panel_meta"].items() if k in PANEL_META_ALLOW})
    pe["panel_meta"] = pm
    pe["meta"] = dict(copy.deepcopy(pm), dataset=name, panel=panel)
    _assert_no_twist(pe["panel_meta"], "pe['panel_meta']")
    _assert_no_twist(pe["meta"], "pe['meta']")
    return pe


def panel_flags(name, panel, e=None):
    """Reasons to distrust a panel that is still a dI/dV map (reported, not refused)."""
    e = ch.load_experiment(name, panel) if e is None else e
    pm, flags = e["panel_meta"], []
    field = pm.get("field_T", 0)
    if isinstance(field, (int, float)) and field != 0:
        flags.append(f"field_T = {field:g} T: Landau quantisation, IPT is zero field")
    v0, dv = calibration(pm)
    if "gate" in e and dv:
        nu = (np.asarray(e["gate"], float) - (v0 or 0.0)) / dv
        span = float(nu.max() - nu.min())
        if span < MIN_NU_SPAN:
            flags.append(f"zoom-in: covers only {span:.2f} units of filling "
                         f"({nu.min():+.2f}..{nu.max():+.2f}); too little cascade to fit")
    if "nu_2d" in e:
        flags.append("filling depends on bias (nu_2d); the 1D gate axis drops this shear")
    return flags


def _pack(pred, axes, diag=None, top=3):
    """Plain-dict view of one fit. With a posterior (cascade -> weight), keeps max_p and the top
    `top` cascades as (cascade, prob), so free-fit posterior diagnostics survive the packing.
    With C's infer_diagnostics `diag`, also keeps r_star (best template correlation: the fit-quality
    number to quote beside every real-data estimate) and at_bound (parameters / axes stuck at an edge)."""
    if pred is None:
        return None
    out = dict(theta=pred.theta, eps=pred.eps, w0w1=pred.w0w1, cascade=pred.cascade,
               sigmas_uncalibrated=dict(theta=pred.theta_sigma, eps=pred.eps_sigma, w0w1=pred.w0w1_sigma))
    if pred.posterior:
        ranked = sorted(pred.posterior.items(), key=lambda kv: kv[1], reverse=True)
        out["max_p"] = float(ranked[0][1])
        out["top3"] = [(str(n), float(p)) for n, p in ranked[:top]]
    if axes is not None:
        out["axes"] = {k: getattr(axes, k) for k in ("v_cnp", "dv_per_nu", "c_nl", "de0", "gamma_tip")}
    if diag is not None:
        out["r_star"] = None if diag.get("r_star") is None else float(diag["r_star"])
        out["at_bound"] = [str(n) for n in diag.get("at_bound", [])]
        if "kept_frac" in diag:
            out["kept_frac"] = float(diag["kept_frac"])
    return out


def _nofit_types(backend):
    """Exception classes that mean 'C could not score this map' (D-041): the backend's own
    NoFitError if it exposes one, plus ch_team.inference.NoFitError."""
    types = []
    own = getattr(backend, "NoFitError", None)
    if isinstance(own, type) and issubclass(own, Exception):
        types.append(own)
    try:
        from .inference import NoFitError
        if NoFitError not in types:
            types.append(NoFitError)
    except ImportError:          # inference not importable: only the backend's own class counts
        pass
    return tuple(types)


def _run_backend(pe, backend):
    """Free and pinned fits -> (fits, preds, status, unfit).

    Backend method, in order of preference: infer_diagnostics (adds r_star / at_bound to the packed
    fit), infer, predict (free only). A NoFitError in one mode leaves that mode None and records the
    reason in unfit[mode]; status is 'unfit: ...' when no mode could be scored. Nothing is faked.
    """
    fits, preds, unfit, status = {}, {}, {}, "fitted"
    nofit = _nofit_types(backend)
    try:
        if hasattr(backend, "infer_diagnostics") or hasattr(backend, "infer"):
            for mode, kw in (("free", {}), ("pinned", pin_kwargs(pe["panel_meta"]))):
                try:
                    if hasattr(backend, "infer_diagnostics"):
                        pred, axes, diag = backend.infer_diagnostics(pe, **kw)
                    else:
                        (pred, axes), diag = backend.infer(pe, **kw), None
                except nofit as err:
                    preds[mode], fits[mode], unfit[mode] = None, None, f"{type(err).__name__}: {err}"
                    continue
                preds[mode], fits[mode] = pred, _pack(pred, axes, diag)
        else:
            fits["pinned"] = None
            status = "fitted (free only: backend has no infer())"
            try:
                pred = backend.predict(pe)
                preds["free"], fits["free"] = pred, _pack(pred, None)
            except nofit as err:
                preds["free"], fits["free"], unfit["free"] = None, None, f"{type(err).__name__}: {err}"
    except NotImplementedError as err:      # C's predict not merged on this branch yet
        return {"free": None, "pinned": None}, {}, f"pending: {err}", {}
    if unfit and all(preds.get(m) is None for m in fits):
        status = "unfit: " + "; ".join(f"{m}: {why}" for m, why in unfit.items())
    elif unfit:
        status = "fitted (" + "; ".join(f"{m} unfit: {why}" for m, why in unfit.items()) + ")"
    return fits, preds, status, unfit


def _same_box(a, b):
    return dict(theta=abs(a.theta - b.theta) <= THETA_TOL_PAD, eps=abs(a.eps - b.eps) <= EPS_TOL_PAD,
                w0w1=abs(a.w0w1 - b.w0w1) < 1e-6)


def _fit_panel(name, panel, bias_info, backend):
    validated = panel in VALIDATED_PANELS.get(name, ())
    label = "validated" if validated else "unvalidated"
    try:
        pe = build_pe(name, panel)
    except ValueError as err:
        return dict(status="refused", validated=validated, label=label, refused_why=str(err), unfit_why={},
                    fits={}, primary=None, prediction=None, flags=[], axis_sensitive=None,
                    theta_axis_sensitive=None, eps_corrected=None, blind_verdicts=None, post_fit_check=None, sigmas_trusted=False)
    fits, preds, status, unfit = _run_backend(pe, backend)
    if status.startswith("unfit"):
        # C refused to score the map (NoFitError): a clean, reasoned refusal, not a crash or a fake fit
        return dict(status="unfit", validated=validated, label=label, unfit_why=unfit, refused_why=status,
                    fits=fits, primary=None, prediction=None, flags=panel_flags(name, panel),
                    axis_sensitive=None, theta_axis_sensitive=None, eps_corrected=None,
                    blind_verdicts=dict(all=dict(verdict="refused", kind="unfit", why=status)),
                    post_fit_check=post_fit_check(None, None), sigmas_trusted=False)
    primary = "pinned" if preds.get("pinned") is not None else "free"
    pred = preds.get(primary)
    # axis_sensitive: any parameter leaves its box (reported on the panel). Only a theta shift may
    # mark theta 'axis-sensitive'; a free/pinned move in refused eps or w0/w1 alone must not.
    axis_sensitive = theta_axis_sensitive = None
    if preds.get("free") is not None and preds.get("pinned") is not None:
        box = _same_box(preds["free"], preds["pinned"])
        axis_sensitive = not all(box.values())
        theta_axis_sensitive = not box["theta"]
    blind = blind_verdicts(pred, bias_info, theta_axis_sensitive, sigmas_trusted=False)

    # --- only after the blind verdicts exist: read the authors' angle as an independent check
    reported = ch.load_experiment(name, panel)["panel_meta"].get("twist_angle_deg")
    return dict(status=status, validated=validated, label=label, unfit_why=unfit, fits=fits, primary=primary,
                prediction=pred, flags=panel_flags(name, panel), axis_sensitive=axis_sensitive,
                theta_axis_sensitive=theta_axis_sensitive, eps_corrected=correct_eps(pred.eps if pred else None, bias_info),
                sigmas_trusted=False, blind_verdicts=blind, post_fit_check=post_fit_check(pred, reported))


def fit_experiment(name, key=None, bias=None, backend=None):
    """Blind fit of one real dataset.

    Returns dict(dataset, status, panels={panel: result}, caveats). Refused datasets return
    status='refused' with the reason and are never pushed through the STM pipeline. Default panels
    are VALIDATED_PANELS[name]; `key` selects any one panel (unvalidated ones are labelled so;
    non-map panels such as zhang2026/fig2b_dmu_dn come back with status 'refused').
    Each panel reports a free-axis and a pinned-axis fit (pin_kwargs); the pinned one is primary.
    `blind_verdicts` never see the authors' angle; `post_fit_check` is the separate comparison.
    `backend` defaults to ch_team.inference; tests and integration checks can pass another module.
    A panel C cannot score (NoFitError, e.g. oh2021/fig1d) comes back with status 'unfit' and the
    reason in refused_why / unfit_why; fits that do run carry r_star and at_bound (infer_diagnostics).
    Dataset status: 'fitted' (every panel), 'partial' (some fitted, the rest refused / unfit),
    'refused' / 'unfit' (none fitted), 'pending' (backend not available).
    """
    if name in REFUSED:
        return dict(dataset=name, status="refused",
                    verdict=dict(verdict="refused", kind="different observable",
                                 why=REFUSED[name]), panels={})
    if name not in FITTED:
        raise ValueError(f"unknown dataset {name!r}; expected one of {FITTED + tuple(REFUSED)}")
    if backend is None:
        from . import inference as backend
    bias = qmc_bias() if bias is None else bias
    panels = [key] if key is not None else list(VALIDATED_PANELS[name])
    res = {p: _fit_panel(name, p, bias, backend) for p in panels}
    if all(r["status"] == "refused" for r in res.values()):
        status = "refused"
    elif all(r["status"] in ("refused", "unfit") for r in res.values()):
        status = "unfit"
    else:
        fitted = [r["prediction"] is not None for r in res.values()]
        if all(fitted):
            status = "fitted"
        elif any(fitted) and all(f or r["status"] in ("refused", "unfit") for f, r in zip(fitted, res.values())):
            status = "partial"          # some panels fitted, the rest cleanly refused / unfit
        else:
            status = "pending"
    return dict(dataset=name, status=status, panels=res, caveats=CAVEATS["all"] + CAVEATS[name],
                qmc_scope=SINGLE_POINT_NOTE)


CONSISTENCY_PAIRS = (
    ("wong2020", "fig1c_low_res", "oh2021", "fig1c", "cross-device (Wong A vs Oh A)"),
    ("wong2020", "fig1c_high_res", "oh2021", "fig1c", "cross-device (Wong A vs Oh A)"),
    ("wong2020", "fig1c_low_res", "wong2020", "fig1c_high_res", "intra-device (same figure)"),
)
INTRA_NOTE = ("wong2020 fig1c_low_res and fig1c_high_res are the same device, tip position and figure: "
              "the only true intra-device control in the bundle. "
              "high_res covers only the hole side (V_g -40..+2.6 V) while IPT is exactly particle-hole "
              "symmetric, so any electron-hole asymmetry in the device biases the high_res fit. A "
              "theta gap here is a lower bound on the fit's own systematic error, not a device effect.")


def consistency_check(bias=None, backend=None):
    """Per-parameter agreement of pinned-axis fits for three pairs (CONSISTENCY_PAIRS).

    Reports theta, eps and w0/w1 separately (one boolean would be dominated by eps, which is
    refused as biased anyway). The intra-device Wong pair calibrates how far the same device can
    drift between panels. The cross-paper pairs compare two different stacks (Oh 2021 Methods:
    "Device B is Device A from Ref. 20"), so they test the organisers' premise, not reproducibility.
    """
    bias = qmc_bias() if bias is None else bias
    cache = {}

    def fit(ds, p):
        if (ds, p) not in cache:
            cache[(ds, p)] = fit_experiment(ds, p, bias, backend)["panels"][p]
        return cache[(ds, p)]

    pairs = {}
    for da, pa_, db, pb_, kind in CONSISTENCY_PAIRS:
        a, b = fit(da, pa_), fit(db, pb_)
        pa, pb = a["prediction"], b["prediction"]
        tag = f"{da}/{pa_} vs {db}/{pb_}"
        if pa is None or pb is None:
            pairs[tag] = dict(kind=kind, status="pending")
            continue
        same = _same_box(pa, pb)
        eps_refused = any(r["blind_verdicts"]["eps"]["verdict"] == "refused" for r in (a, b))
        per = dict(
            theta=dict(delta=round(pa.theta - pb.theta, 4), consistent=same["theta"], tol=THETA_TOL),
            eps=dict(delta=round(pa.eps - pb.eps, 4), consistent=same["eps"], tol=EPS_TOL,
                     note="eps refused as biased on both: agreement or not is uninformative"
                     if eps_refused else None),
            w0w1=dict(delta=round(pa.w0w1 - pb.w0w1, 4), consistent=same["w0w1"],
                      note="w0/w1 refused as uncalibrated"))
        pairs[tag] = dict(kind=kind, basis=(a["primary"], b["primary"]), per_parameter=per,
                          summary=", ".join(f"{k} {'consistent' if v['consistent'] else 'inconsistent'}"
                                            for k, v in per.items()))
    return dict(pairs=pairs, device_a=DEVICE_A, intra_device_note=INTRA_NOTE,
                device_a_citation=DEVICE_A_CITATION,
                metadata_note='both papers say "Device A", but Oh 2021 Methods (arXiv:2109.13944) states '
                '"Device B is Device A from Ref. 20 [Wong 2020]". The bundled oh2021/fig1c is Oh Device A '
                "(1.13 deg, 0.4 % heterostrain, 12.12 V per nu, 0.25 K); Wong Device A (1.06 deg, 0.1 % "
                "strain, 9.48 V per nu, ~6 K) is Oh Device B, not converted in the bundle. The wong vs oh "
                "pairs are cross-device; wong2020 fig1c_low_res vs fig1c_high_res is the true "
                "intra-device control.")
