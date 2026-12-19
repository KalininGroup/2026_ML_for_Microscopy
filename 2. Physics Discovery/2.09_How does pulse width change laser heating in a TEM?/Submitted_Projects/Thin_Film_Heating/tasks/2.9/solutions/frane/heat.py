"""2.9 Laser heating of WSex on graphene / MoSe2 in a TEM: how much does a shorter pulse change the temperature?

One command:  python heat.py --starter <unzipped starter folder> --out out [--power 9.2] [--widths 10 0.3] [--n 3000]
Needs numpy, scipy, matplotlib.

Radial heat-flow model. The hole in the middle (r < 1.25 um) is film only; outside it the film lies on the perforated 200 nm SiNx window, whose
edge (silicon frame) stays at the start temperature. Film and membrane under it share one temperature. Laser: elliptical Gaussian from the package,
averaged over angle. Linear model, so each case is solved exactly by eigen-decomposition (no time-step error).
Values marked PACKAGE come from the starter. Values marked PRIOR are my literature-style ranges, NOT measurements of this sample. The draws are
weighted by the published continuous-wave value (about 17 K/mW, bare MoSe2, 77 K mount): that value is therefore FITTED, not predicted.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh

p = argparse.ArgumentParser(); p.add_argument("--starter", required=True); p.add_argument("--out", default="out"); p.add_argument("--power", type=float, default=9.2)
p.add_argument("--widths", type=float, nargs=2, default=[10, .3], help="long and short pulse, ms"); p.add_argument("--n", type=int, default=4000); p.add_argument("--nodes", type=int, default=160)
p.add_argument("--cw-sigma", type=float, default=.25); a = p.parse_args()
O = Path(a.out); O.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0); T0 = 298.; SB = 5.67e-8
meta = {r["record_id"]: r for r in csv.DictReader(open(Path(a.starter) / "published-exposure-metadata.csv"))}; g, m = meta["S1-c"], meta["S2-c"]; f = lambda r, k: float(r[k])
A_, B_, HOLE, PITCH, T_SIN, W = f(m, "reported_spot_a_um") * 1e-6, f(m, "reported_spot_b_um") * 1e-6, f(m, "grid_hole_diameter_um") * 1e-6, f(m, "grid_hole_pitch_um") * 1e-6, f(m, "grid_membrane_thickness_nm") * 1e-9, f(m, "grid_window_width_mm") * 1e-3
A_PRE, A_GR, A_MO = f(m, "estimated_initial_precursor_absorptance_at_785nm_pct") / 100, f(g, "estimated_substrate_absorptance_at_785nm_pct_low") / 100, [f(m, f"estimated_substrate_absorptance_at_785nm_pct_{s}") / 100 for s in ("low", "high")]
RH, RO, PHI = HOLE / 2, W / np.sqrt(np.pi), np.pi / 4 * (HOLE / PITCH) ** 2          # hole radius; circle with the window's area; open fraction (square array: PRIOR)
E_ = np.r_[RH * (1 - np.linspace(1, 0, a.nodes // 4) ** 1.5), np.geomspace(RH, RO, a.nodes - a.nodes // 4)[1:]]; C_ = (E_[1:] + E_[:-1]) / 2; AR = np.pi * np.diff(E_ ** 2); IN = C_ < RH; CEN = AR * IN / AR[IN].sum()
TH = (np.arange(48) + .5) * 2 * np.pi / 48


def beam(scale):
    """Share of the laser power falling on each ring; scale 1: a, b are 1/e2 radii, 0.5: they are diameters."""
    x, y = A_ * scale, B_ * scale; s = 8; r = E_[:-1, None] + (np.arange(s) + .5) / s * np.diff(E_)[:, None]
    return (2 / (np.pi * x * y) * np.exp(-2 * r[..., None] ** 2 * (np.cos(TH) ** 2 / x ** 2 + np.sin(TH) ** 2 / y ** 2)).mean(-1) * r).sum(1) / s * np.diff(E_) * 2 * np.pi


BEAM = {1: beam(1.), .5: beam(.5)}


class Case:
    """kt_f: sheet conductance of the film W/K; c_f: heat capacity per area J/m2K; k_s, c_s: SiNx; h: radiation W/m2K."""
    def __init__(s, kt_f, c_f, k_s, c_s, h, absorb, scale):
        kt = np.where(E_[1:-1] <= RH * 1.0001, kt_f, kt_f + k_s * T_SIN * (1 - PHI) / (1 + PHI)); c = np.where(IN, c_f, c_f + c_s * T_SIN * (1 - PHI)) * AR      # Maxwell factor for a sheet with holes
        G = 2 * np.pi * E_[1:-1] * kt / np.diff(C_); n = len(C_); K = np.zeros((n, n)); i = np.arange(n - 1)
        K[i, i] += G; K[i + 1, i + 1] += G; K[i, i + 1] -= G; K[i + 1, i] -= G
        K[-1, -1] += 2 * np.pi * RO * (kt_f + k_s * T_SIN * (1 - PHI) / (1 + PHI)) / (RO - C_[-1]); K[np.arange(n), np.arange(n)] += h * AR
        q = 1 / np.sqrt(c); s.l, V = eigh(K * q[:, None] * q); s.V = V * q[:, None]; s.b = s.V.T @ (BEAM[scale] * absorb)
    def heat(s, t, P): return (s.V * (s.b * -np.expm1(-s.l * t) / s.l)).sum(1) * P                       # rise at every radius after t seconds of laser
    def steady(s, P): return s.V @ (s.b / s.l) * P
    def curve(s, t, w, P):                                                                                  # mean rise over the hole during and after the pulse
        v = CEN @ s.V; on = -np.expm1(-np.outer(np.minimum(t, w), s.l)) * np.exp(-np.outer(np.maximum(t - w, 0), s.l)); return (on * (v * s.b / s.l)).sum(1) * P


U = lambda lo, hi: rng.uniform(lo, hi); L = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
def draw():
    d = dict(k_mo=L(15, 60), k_gr=L(300, 3000), k_ws=L(.2, 3), t_ws=L(1e-9, 6e-9), k_s=L(2, 15), c_s=U(1.8e6, 2.6e6), eps=U(.02, .35),         # PRIOR: W/mK, m, J/m3K, emissivity
             a_mo=U(*A_MO), a_pre=A_PRE * U(.6, 1.4), eta=L(.3, 1), cold_s=U(.35, .8), cold_mo=U(1, 3), scale=1 if rng.random() < .7 else .5)        # absorptances PACKAGE; eta: share of the nominal power reaching the film
    h = 8 * d["eps"] * SB * 400 ** 3; cf = {"g": .335e-9 * 2.2e6 * .72, "m": .65e-9 * 6.9e6 * .28}; ws = d["t_ws"] * 9.0e6 * .22                 # both faces radiate; film heat capacity t * rho * cp
    kw = d["k_ws"] * d["t_ws"]; kg, km = d["k_gr"] * .335e-9, d["k_mo"] * .65e-9
    mk = lambda k, c, A, ks=d["k_s"], cs=d["c_s"], hh=h: Case(k, c, ks, cs, hh, A * d["eta"], d["scale"])
    cw = mk(km * d["cold_mo"], cf["m"] * .45, d["a_mo"], d["k_s"] * d["cold_s"], d["c_s"] * .3, h * (120 / 400) ** 3)                              # bare MoSe2 on a 77 K mount
    d["cw"] = CEN @ cw.steady(1e-3); return d, mk(kg + kw, cf["g"] + ws, A_GR + d["a_pre"]), mk(km + kw, cf["m"] + ws, d["a_mo"] + d["a_pre"])


def wq(x, w, q): i = np.argsort(x); c = np.cumsum(w[i]); return np.interp(np.array(q) * c[-1], c, np.asarray(x)[i])
def exciton_slope():
    """Own check of the 17 K/mW: temperature from the digitised exciton energies with O'Donnell-Chen (S 1.96, 15 meV: PRIOR), slope through the 77 K point."""
    r = list(csv.DictReader(open(Path(a.starter) / "figure-s10-cw-mose2-eels.csv"))); P = np.array([float(x["reported_laser_power_mW"]) for x in r]); E = np.array([float(x["approx_exciton_A_peak_eV"]) for x in r])
    T = np.linspace(77, 1500, 8000); s = -1.96 * .015 * (1 / np.tanh(.015 / (2 * 8.617e-5 * T)) - 1); s -= s[0]; t = np.interp(-(E - E[0]), -s, T) - 77; return float((P * t).sum() / (P * P).sum()), P.tolist(), t.round(0).tolist()


P = a.power * 1e-3; wl, ws_ = [w * 1e-3 for w in a.widths]; D = [draw() for _ in range(a.n)]; cw = np.array([d["cw"] for d, *_ in D]); w = np.exp(-.5 * (np.log(cw / 17) / a.cw_sigma) ** 2); w /= w.sum()
R = {"S1 graphene, long": np.array([CEN @ G.heat(wl, P) for _, G, M in D]), "S2 MoSe2, long": np.array([CEN @ M.heat(wl, P) for _, G, M in D]), "S2 MoSe2, short": np.array([CEN @ M.heat(ws_, P) for _, G, M in D])}
ratio = R["S2 MoSe2, short"] / R["S2 MoSe2, long"]; edge = np.array([(lambda h: h[0] - np.interp(RH, C_, h))(M.heat(ws_, P)) for _, G, M in D]); st = np.array([CEN @ M.steady(P) for _, G, M in D])
t90 = []
tt = np.geomspace(1e-9, .2, 240)
for _, G, M in D: c = M.curve(tt, 1, P); t90.append([np.interp(q * c[-1], c, tt) for q in (.5, .9)])
t90 = np.array(t90); Q = [.05, .5, .95]
res = dict(power_mW=a.power, widths_ms=a.widths, draws=a.n, effective_draws=float(1 / (w ** 2).sum()), cw_prior_K_per_mW=np.quantile(cw, Q).tolist(), cw_fitted_K_per_mW=wq(cw, w, Q).tolist(), exciton_check=exciton_slope(),
           end_of_pulse_K={k: (T0 + wq(v, w, Q)).tolist() for k, v in R.items()}, end_of_pulse_K_without_cw_fit={k: (T0 + np.quantile(v, Q)).tolist() for k, v in R.items()}, short_over_long_rise=wq(ratio, w, Q).tolist(),
           drop_K=wq(R["S2 MoSe2, long"] - R["S2 MoSe2, short"], w, Q).tolist(), centre_minus_edge_short_K=wq(edge, w, Q).tolist(), time_to_50pct_s=wq(t90[:, 0], w, Q).tolist(), time_to_90pct_s=wq(t90[:, 1], w, Q).tolist(),
           zero_power_max_K=float(max(abs(D[0][1].heat(wl, 0.)).max(), abs(D[0][2].heat(wl, 0.)).max())), sensitivity={})
G0 = D[0][2]; res["beam_power_on_grid"] = {str(k): float(v.sum()) for k, v in BEAM.items()}; res["long_time_equals_steady"] = float(abs(G0.heat(50., P) - G0.steady(P)).max())
from scipy.stats import spearmanr
ix = rng.choice(a.n, 4000, p=w)
for k in D[0][0]:
    v = np.array([d[k] for d, *_ in D]); res["sensitivity"][k] = [round(float(spearmanr(v[ix], y[ix])[0]), 2) for y in (R["S2 MoSe2, long"], ratio)]
json.dump(res, open(O / "results.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ix = rng.choice(a.n, 300, p=w); fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); col = {"S1 graphene, long": "#2a78d6", "S2 MoSe2, long": "#e34948", "S2 MoSe2, short": "#1baf7a"}
for k, wd, j in (("S1 graphene, long", wl, 1), ("S2 MoSe2, long", wl, 2), ("S2 MoSe2, short", ws_, 2)):
    for x, t in ((ax[0], np.linspace(0, 2.5 * wl, 500)), (ax[1], np.geomspace(1e-8, 3 * wl, 400))):
        c = T0 + np.array([D[i][j].curve(t, wd, P) for i in ix]); lo, md, hi = np.quantile(c, [.05, .5, .95], axis=0); x.plot(t * 1e3, md, color=col[k], label=f"{k.split(',')[0]}, {wd * 1e3:g} ms"); x.fill_between(t * 1e3, lo, hi, color=col[k], alpha=.13, lw=0)
ax[1].set_xscale("log"); ax[0].set_title(f"Heating and cooling, {a.power:g} mW"); ax[1].set_title("Same curves, logarithmic time")
for x in ax: x.set_xlabel("time since laser on (ms)"); x.set_ylabel("mean film temperature over the hole (K)"); x.grid(alpha=.25)
ax[0].legend(frameon=False); fig.tight_layout(); fig.savefig(O / "curves.png", dpi=150)
print(json.dumps(res, indent=1))
