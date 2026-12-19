"""Challenge 2.9: temperature of a laser-heated film for long and short pulses. `python run.py` does everything.

python run.py [--power 9.2] [--pulse-us 300] [--long-us 10000] [--samples 1000] [--seed 1]
Writes results/summary.json, results/checks.txt, results/sensitivity.csv, results/curves.npz.
"""
import argparse, csv, json, pathlib
import numpy as np
from heat import (Membrane, SQUARE_TO_DISC, gauss_disc_steady, gauss_sheet_transient, lumped, window_series)

OUT = pathlib.Path(__file__).parent / "results"
KB = 8.617e-5                                   # eV/K
T0, HOLE, PITCH, HALF = 298.0, 1.25e-6, 4.5e-6, 250e-6
KCW, KCW_SD = 17.0, 3.0                         # K/mW, published estimate; spread is ours (see eels_slope)

# name: (low, high, "lin" or "log"). Sources in README and in the starter package.
RANGES = {
    "A_mose2": (0.05, 0.07, "lin"),             # absorptance, starter package
    "A_wse": (0.035, 0.065, "lin"),             # 5 % in the starter package, +-30 % is ours
    "A_gr": (0.022, 0.024, "lin"),              # 2.3 %
    "hot_factor": (0.6, 1.0, "lin"),            # MoSe2 absorbs less at 785 nm once its exciton has moved away (assumed)
    "support_factor": (0.6, 1.1, "lin"),        # film on nitride: coverage and interference (assumed)
    "w_um": (4.39 * 0.9, 4.39 * 1.1, "lin"),    # sqrt(3.7 x 5.2); wider reading tested separately
    "k_sin": (2.5, 4.0, "lin"),                 # W/m/K, Ftouni 2015 and the values it lists
    "k_cold": (0.6, 1.0, "lin"),                # nitride conductivity in the 77 K experiment / at 300 K (assumed)
    "c_sin": (700, 1100, "lin"),                # J/kg/K, 800 at 300 K; more when hot
    "emiss": (0.05, 0.2, "lin"),                # 0.11 computed for 200 nm (Zhang 2021)
    "k_mose2": (20, 77, "log"),                 # suspended monolayer: 20 (Saleta Reig 2021) to 59+18 (Zhang 2015)
    "k_mose2_sup": (13, 35, "log"),             # supported 24+-11 (Zhang 2015)
    "k_gr": (1000, 3000, "log"),                # suspended CVD graphene
    "k_gr_sup": (200, 600, "log"),              # supported; 600 is the clean value, residues lower it
    "h_mose2": (1e5, 3e7, "log"),               # contact conductance W/m2/K; 1e5 is Zhang 2015 on SiO2
    "h_gr": (5e6, 1e8, "log"),
    "d_wse_nm": (0.7, 2.1, "lin"),              # 1 to 3 layers
    "k_wse": (0.2, 2.0, "log"),                 # disordered selenide (assumed)
}


def nominal():
    return {k: (a + b) / 2 if s == "lin" else float(np.sqrt(a * b)) for k, (a, b, s) in RANGES.items()}


def draw(rng):
    return {k: rng.uniform(a, b) if s == "lin" else float(np.exp(rng.uniform(np.log(a), np.log(b))))
            for k, (a, b, s) in RANGES.items()}


def build(v, substrate, precursor=True, cold=False, **extra):
    """Membrane for one set of material values; response to 1 W of nominal laser power. `extra` overrides entries."""
    gr = substrate == "graphene"
    d, C = (0.335e-9, 2.0e6) if gr else (0.65e-9, 1.87e6)
    kf, ks = (v["k_gr"], v["k_gr_sup"]) if gr else (v["k_mose2"], v["k_mose2_sup"])
    A = v["A_gr"] if gr else v["A_mose2"] * (1 if cold else v["hot_factor"])
    dw = v["d_wse_nm"] * 1e-9 if precursor else 0
    p = dict(
        hole=HOLE, R=HALF * SQUARE_TO_DISC, w=v["w_um"] * 1e-6, porosity=np.pi * HOLE**2 / PITCH**2,
        kd_film_free=kf * d + v["k_wse"] * dw, kd_film_sup=ks * d + v["k_wse"] * dw, Cd_film=C * d + 2.0e6 * dw,
        k_sin=v["k_sin"] * (v["k_cold"] if cold else 1), d_sin=200e-9, c_sin=v["c_sin"], rho_sin=3000,
        A_film=A + (v["A_wse"] if precursor else 0), support_factor=v["support_factor"], A_sin=2e-4,
        h=v["h_gr"] if gr else v["h_mose2"], emiss=v["emiss"], T_rad=150 if cold else 400)
    if "flake" in extra:
        extra = dict(kd_out=v["k_wse"] * dw + 1e-13, A_out=v["A_wse"] if precursor else 0, **extra)
    return Membrane({**p, **extra})


def case(m, scale, theta, P, pulse, t=None):
    """Centre rise. `scale` = measured / predicted steady heating of the reference experiment.

    theta = 0: the missing heat was never absorbed (time scales unchanged).
    theta = 1: the heat flows away faster (all conductances / scale, so everything happens 1/scale times sooner).
    """
    f = scale**(-theta)
    t = pulse if t is None else t
    return scale * m.centre(np.asarray(t) * f, pulse * f, P)


def eels_slope():
    """Re-reading of the published shift of the exciton with laser power."""
    P = np.array([0, 5.4, 9.2, 13.5, 16.1, 23.5, 27.5])
    E = np.array([1.560, 1.541, 1.513, 1.505, 1.484, 1.429, 1.404])
    (a, b), cov = np.polyfit(P, E, 1, cov=True)
    # 1.63 eV at 77 K and 1.55 eV at room temperature (Ugeda 2014): 0.36 meV/K, read as 0.32 to 0.40
    return {"meV_per_mW": -a * 1e3, "sd": cov[0, 0]**.5 * 1e3, "K_per_mW": -a / 0.36e-3,
            "K_per_mW_range": [-a / 0.40e-3, -a / 0.32e-3]}


def checks(log, P, short):
    v = nominal()
    m = build(v, "mose2")
    log("ZERO POWER: largest rise over all nodes and times:",
        max(np.abs(m.rise(t, short, 0.0)).max() for t in (0, short / 2, short, 1e-2)), "K")
    kd, Cd, w, R = 6e-7, 0.48, 4.39e-6, HALF * SQUARE_TO_DISC
    flat = Membrane(dict(hole=1e-9, R=R, w=w, porosity=0, kd_film_free=kd / 2, kd_film_sup=kd / 2, Cd_film=Cd / 2,
                         k_sin=kd / 2 / 200e-9, d_sin=200e-9, c_sin=Cd / 2 / 3000 / 200e-9, rho_sin=3000, A_film=1,
                         support_factor=1, A_sin=0, h=1e12, emiss=0, T_rad=300), n_hole=3, n_out=200)
    log("\nANALYTICAL SOLUTIONS, plain sheet, centre rise for 60 uW absorbed (K)")
    for t in (1e-5, 3e-4):
        log(f"  t = {t:.0e} s: model {flat.centre(t, P=6e-5)[0]:.2f}  exact, infinite sheet {gauss_sheet_transient(t, 6e-5, kd, kd/Cd, w):.2f}")
    log(f"  steady: model {flat.centre(np.inf, P=6e-5)[0]:.2f}  exact, disc {gauss_disc_steady(6e-5, kd, w, R):.2f}  "
        f"exact, square window and elliptical beam {window_series(0, 0, np.inf, 6e-5, kd, Cd, 3.7e-6, 5.2e-6, HALF, 900):.2f}")
    en = m.rise(1e-3, 1e-3, 1.0)
    stored = (m.M * en).sum()
    ts = np.linspace(0, 1e-3, 4001)
    g = np.array([m.K.sum(0) @ m.rise(t, 1e-3, 1.0) for t in ts])
    log(f"  energy: absorbed {m.absorbed*1e-3:.6f}  stored + lost {stored + (0.5 * (g[1:] + g[:-1]) * np.diff(ts)).sum():.6f} (J per W, 1 ms)")

    log("\nPUBLISHED FINITE-ELEMENT RESULT (Wu 2018, 20 nm AgNi on 20 nm SiO2, 50 um window), centre temperature (C)")
    kd, Cd, A = 88 * 20e-9 + 1 * 20e-9, (340 * 9700 + 710 * 3440) * 20e-9, 0.31 * (1 - np.exp(-5.52e7 * 20e-9))
    for name, f in (("radii read as 1/e2", 1), ("radii read as 1/e", 2**.5)):
        s = lambda mw, t, x=0, y=0: 20 + window_series(x, y, t, A * mw * 1e-3, kd, Cd, 3.7e-6 * f, 5.2e-6 * f, 25e-6)
        log(f"  {name}: 12.8 mW {s(12.8, np.inf):.0f} (published 520), 22.2 mW {s(22.2, np.inf):.0f} (890), 36.5 mW {s(36.5, np.inf):.0f} (1445), "
            f"36.5 mW 20 us {s(36.5, 2e-5):.0f} (1310), 8 um off centre {s(36.5, np.inf, 8e-6):.0f}-{s(36.5, np.inf, 0, 8e-6):.0f} (940)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--power", type=float, default=9.2, help="mW")
    ap.add_argument("--pulse-us", type=float, default=300)
    ap.add_argument("--long-us", type=float, default=10000)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    P, short, long = a.power * 1e-3, a.pulse_us * 1e-6, a.long_us * 1e-6
    OUT.mkdir(exist_ok=True)
    lines = []

    def log(*x):
        lines.append(" ".join(str(i) for i in x)); print(lines[-1])

    checks(log, P, short)
    e = eels_slope()
    log(f"\nCONTINUOUS-WAVE REFERENCE: shift {e['meV_per_mW']:.2f} +- {e['sd']:.2f} meV/mW -> {e['K_per_mW']:.1f} K/mW "
        f"(range {e['K_per_mW_range'][0]:.0f}-{e['K_per_mW_range'][1]:.0f}); published about 17")

    rng = np.random.default_rng(a.seed)
    cases = {"graphene_long": ("gr", long), "mose2_long": ("mo", long), "mose2_short": ("mo", short)}
    t = np.unique(np.r_[0, np.geomspace(1e-7, 0.1, 160), short, long, short + np.geomspace(1e-7, .05, 80), long + np.geomspace(1e-7, .05, 80)])
    widths = np.geomspace(1e-6, long, 60)
    sweep = {0: [], 1: []}
    rec, curves = [], {f"{c}_{th}": [] for c in cases for th in (0, 1)}
    for i in range(a.samples):
        v = draw(rng)
        bare, gr, mo = build(v, "mose2", False, True), build(v, "graphene"), build(v, "mose2")
        prior = bare.centre(np.inf, P=1e-3)[0]
        scale = max(rng.normal(KCW, KCW_SD), 5) / prior
        d = dict(prior_cw=prior, scale=scale, prior_mose2_long=mo.centre(long, P=P)[0])
        for th in (0, 1):
            for c, (s, pulse) in cases.items():
                m = gr if s == "gr" else mo
                d[f"{c}_{th}"] = case(m, scale, th, P, pulse)[0]
                if i < 200:
                    curves[f"{c}_{th}"].append(case(m, scale, th, P, pulse, t))
            f = scale**-th
            if i < 200:
                sweep[th].append(case(mo, scale, th, P, long, widths) / d[f"mose2_long_{th}"])
            for nm, pulse in (("short", short), ("long", long)):
                x = scale * mo.rise(pulse * f, P=P)
                d[f"hole_drop_{nm}_{th}"] = x[0] - x[mo.s - 1]
                d[f"spot_drop_{nm}_{th}"] = x[0] - np.interp(v["w_um"] * 1e-6, mo.r, x[:mo.n])
        for th in (0, 1):
            d[f"ratio_{th}"] = d[f"mose2_short_{th}"] / d[f"mose2_long_{th}"]
        rec.append(d)
    q = lambda k: [float(x) for x in np.percentile([r[k] for r in rec], [5, 50, 95])]
    pool = lambda k: [float(x) for x in np.percentile([r[f"{k}_{th}"] for r in rec for th in (0, 1)], [5, 50, 95])]

    show = lambda fmt, x: fmt.format(x[1], x[0], x[2])

    log(f"\nBEFORE CALIBRATION the literature values give {q('prior_cw')[1]:.0f} K/mW ({q('prior_cw')[0]:.0f}-{q('prior_cw')[2]:.0f}) for bare MoSe2: "
        f"measured/predicted = {q('scale')[1]:.2f} ({q('scale')[0]:.2f}-{q('scale')[2]:.2f})")
    log(f"\nEND-OF-PULSE RISE in K at {a.power} mW: median (5-95 %)")
    S = {"power_mW": a.power, "short_us": a.pulse_us, "long_us": a.long_us, "prior_cw_K_per_mW": q("prior_cw"), "scale": q("scale"), "eels": e}
    for k in list(cases) + ["ratio", "hole_drop_short", "spot_drop_short", "hole_drop_long", "spot_drop_long"]:
        S[k] = {"less_absorbed": q(k + "_0"), "better_cooled": q(k + "_1"), "both": pool(k)}
        fmt = "{:.2f} ({:.2f}-{:.2f})" if k == "ratio" else "{:.0f} ({:.0f}-{:.0f})"
        log(f"  {k:16s} less power absorbed {show(fmt, S[k]['less_absorbed']):20s} better cooled {show(fmt, S[k]['better_cooled'])}")

    # One-temperature balance of the heated spot (area pi w2), fitted to the same 17 K/mW
    v = nominal(); w = v["w_um"] * 1e-6
    area = np.pi * w**2
    C = area * (1.87e6 * 0.65e-9 + v["c_sin"] * 3000 * 200e-9 * (1 - np.pi * HOLE**2 / PITCH**2))
    Pabs = (1 - np.exp(-2)) * 1e-3
    G = Pabs * v["A_mose2"] / KCW
    A_load = v["A_mose2"] * v["hot_factor"] + v["A_wse"]
    S["lumped"] = {"C_J_per_K": C, "G_W_per_K": G, "tau_us": C / G * 1e6}
    for c, A, pulse in (("graphene_long", v["A_gr"] + v["A_wse"], long), ("mose2_long", A_load, long), ("mose2_short", A_load, short)):
        S["lumped"][c] = float(lumped(np.array(pulse), pulse, Pabs * A * a.power, C, G))
    log(f"  one-temperature balance: time constant {C/G*1e6:.1f} us, rises {S['lumped']['graphene_long']:.0f} / {S['lumped']['mose2_long']:.0f} / {S['lumped']['mose2_short']:.0f} K, ratio 1.00")

    # The published beam radii (3.7 and 5.2 um) fit Wu 2018 better as 1/e than as 1/e2, the definition they print: give both
    rng, wide = np.random.default_rng(a.seed), []
    for i in range(a.samples):
        v = draw(rng)
        v["w_um"] *= 2**.5
        mo, gr = build(v, "mose2"), build(v, "graphene")
        scale = max(rng.normal(KCW, KCW_SD), 5) / build(v, "mose2", False, True).centre(np.inf, P=1e-3)[0]
        for th in (0, 1):
            L, Sh = case(mo, scale, th, P, long)[0], case(mo, scale, th, P, short)[0]
            wide.append((th, case(gr, scale, th, P, long)[0], L, Sh, Sh / L))
    wide = np.array(wide)
    pc = lambda x: [float(y) for y in np.percentile(x, [5, 50, 95])]
    S["beam_1_over_e"] = {"graphene_long": pc(wide[:, 1]), "mose2_long": pc(wide[:, 2]), "mose2_short": pc(wide[:, 3]), "ratio": pc(wide[:, 4]),
                          "ratio_less_absorbed": pc(wide[wide[:, 0] == 0, 4]), "ratio_better_cooled": pc(wide[wide[:, 0] == 1, 4])}
    log("\nBEAM RADII READ AS 1/e (both readings of the calibration together); the table above reads them as 1/e2")
    for k, x in S["beam_1_over_e"].items():
        log(f"  {k:20s} " + show("{:.2f} ({:.2f}-{:.2f})" if "ratio" in k else "{:.0f} ({:.0f}-{:.0f})", x))

    # Published pulses on the same system: 300 us at 28 mW keeps the film (20 pulses, 6 ms in all), 10 ms pulses (5, 50 ms in all)
    # start to open holes at 14.9 mW and have stripped large patches at 16.7 mW
    log("\nLIMIT ON (rise after 300 us)/(rise after 10 ms) from the published images, by activation energy of the loss")
    med = S["mose2_long"]["both"][1] / a.power
    S["published_limit"] = {}
    for P10 in (14.9, 16.7):
        for Ea in (1.0, 2.0, 3.0, np.inf):
            T1 = T0 + P10 * med
            lim = [(1 / (1 / T1 - KB * np.log(50 / x) / Ea) - T0) / (28 * med) for x in (6, 3, 0.3)]
            S["published_limit"][f"{P10}_{Ea}"] = lim
            log(f"  film lost at {P10} mW, Ea = {Ea} eV: {lim[0]:.2f} (20 pulses at 28 mW); {lim[1]:.2f} (10 pulses); {lim[2]:.2f} (the single pulse)")

    # Other reading of the reference: MoSe2 flakes only over the hole, so only the precursor heats the nitride
    v = dict(nominal(), support_factor=0)
    sc = KCW / build(v, "mose2", False, True).centre(np.inf, P=1e-3)[0]
    v["support_factor"] = 0.85 * v["A_wse"] / (v["A_mose2"] * v["hot_factor"] + v["A_wse"])
    m = build(v, "mose2")
    S["mose2_only_over_hole"] = dict(scale=sc, long=case(m, sc, 0, P, long)[0], short=case(m, sc, 0, P, short)[0])
    log("\nIF MoSe2 COVERS ONLY THE HOLE in the reference: measured/predicted {scale:.2f}, rises {long:.0f} and {short:.0f} K".format(**S["mose2_only_over_hole"]))
    S["matched_power_mW"] = [a.power / x for x in S["ratio"]["both"][::-1]]
    log("POWER of the short pulse that gives the temperature of the long one: {1:.1f} mW ({0:.1f}-{2:.1f})".format(*S["matched_power_mW"]))

    log("\nONE AT A TIME (nominal, less power absorbed): short/long ratio and rise after the long pulse, at low and high value")
    rows = []
    for k, (lo, hi, _) in list(RANGES.items()) + [("beam read as 1/e", (4.39, 4.39 * 2**.5, "")), ("window half side um", (125, 250, ""))]:
        r = []
        for x in (lo, hi):
            v = nominal()
            if k in v: v[k] = x
            if "beam" in k: v["w_um"] = x
            global HALF
            keep, HALF = HALF, (x * 1e-6 if "window" in k else HALF)
            sc = KCW / build(v, "mose2", False, True).centre(np.inf, P=1e-3)[0]
            m = build(v, "mose2"); HALF = keep
            L, Sh = case(m, sc, 0, P, long)[0], case(m, sc, 0, P, short)[0]
            r += [Sh / L, L]
        rows.append([k, lo, hi, *np.round(r, 3)])
        log(f"  {k:20s} ratio {r[0]:.2f} .. {r[2]:.2f}   rise {r[1]:.0f} .. {r[3]:.0f} K")
    with open(OUT / "sensitivity.csv", "w", newline="") as f:
        csv.writer(f).writerows([["parameter", "low", "high", "ratio_low", "rise_low_K", "ratio_high", "rise_high_K"], *rows])
    np.savez_compressed(OUT / "curves.npz", t=t, widths=widths, sweep_0=np.percentile(sweep[0], [5, 50, 95], axis=0),
                        sweep_1=np.percentile(sweep[1], [5, 50, 95], axis=0), **{k: np.percentile(np.array(x), [5, 50, 95], axis=0) for k, x in curves.items()})
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))
    (OUT / "checks.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
