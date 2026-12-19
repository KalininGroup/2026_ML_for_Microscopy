#!/usr/bin/env python3
"""Film/membrane interface conductance in the membrane FEM.

The film and the SiNx membrane become two coupled sheets in the supported region (r > R_hole):

    C_f dTf/dt - div(kappa_f grad Tf) = q_f - g (Tf - Tm)
    C_m dTm/dt - div(kappa_m grad Tm) = q_m + g (Tf - Tm),     g = G_int x (contact fraction)

G_int [W/m^2K] is the film-to-membrane interface conductance; the contact fraction is 1 on the solid ring and
(1 - porosity) in the hole lattice.  G_int -> infinity recovers fem_membrane.Sheet.  The mesh is refined to about 4 nm
at the hole edge so that the transfer length sqrt(kappa_f / G_int) (25-250 nm) is resolved.

    python fem_interface.py          # about 3 minutes; writes outputs/fem_interface.json and fig9_interface.png
"""
import json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from dataclasses import replace

from pulse_heating import Model, OUT, T0, A_total
from fem_membrane import Membrane, Config, Sheet, beam_avg, film_C, calibrate as calibrate_perfect
from fem_study import CONFIGS, sample, pct

G_VALUES = [2e5, 1e6, 2e6, 1e7, 2e7, 1e8, 1e9]        # W/m^2K; 1e9 is effectively perfect contact
MESH = dict(h_in=0.04, h_edge=0.004, growth=1.05, n_steps=120)


def make_mesh(R_um, R_out_um, h_in, h_edge, growth):
    # inside the hole: spacing shrinks geometrically from h_in at the centre to h_edge at the edge
    pts, r = [0.0], 0.0
    # build from the edge inwards, then mirror
    inner, h, x = [], h_edge, R_um
    while x > 0:
        inner.append(x)
        x -= h
        h = min(h * growth, h_in)
    pts = sorted(set([0.0] + inner))
    out, h, x = [], h_edge, R_um
    while x < R_out_um:
        h *= growth
        x = min(x + h, R_out_um)
        out.append(x)
    return np.array(pts + out) * 1e-6


class SheetCoupled:
    def __init__(self, m: Model, mem: Membrane, absorb, kappa_film, film_C_, A_film, G_int, mesh=MESH):
        self.m = m
        r = self.r = make_mesh(m.hole_r_um, mem.R_out_um, mesh["h_in"], mesh["h_edge"], mesh["growth"])
        n = self.n = len(r)
        iR = self.iR = int(np.argmin(abs(r - m.hole_r_um * 1e-6)))
        self.nm = n - iR                                   # membrane nodes iR..n-1
        N = self.N = n + self.nm
        h = np.diff(r); r1, r2 = r[:-1], r[1:]
        rc = 0.5 * (r1 + r2)
        sup = np.arange(n - 1) >= iR                       # supported elements
        solid = sup & (rc < (m.hole_r_um + mem.ring_um) * 1e-6)
        fk = np.where(solid, 1.0, mem.k_factor); fC = np.where(solid, 1.0, 1 - mem.porosity)
        kap_m = mem.k_W_mK * mem.t_nm * 1e-9; C_m = mem.rho * mem.c * mem.t_nm * 1e-9
        m11, m12, m22 = h * (3 * r1 + r2) / 12, h * (r1 + r2) / 12, h * (r1 + 3 * r2) / 12
        rows, cols, Kv, Mv = [], [], [], []

        def add(i, j, k=0.0, mm=0.0):
            rows.append(i); cols.append(j); Kv.append(k); Mv.append(mm)

        for e in range(n - 1):
            kf = kappa_film * 0.5 * (r1[e] + r2[e]) / h[e]
            nodes_f = (e, e + 1)
            mel = ((m11[e], m12[e]), (m12[e], m22[e]))
            for a in range(2):
                for b in range(2):
                    add(nodes_f[a], nodes_f[b], kf * (1 if a == b else -1), film_C_ * mel[a][b])
            if sup[e]:
                km = fk[e] * kap_m * 0.5 * (r1[e] + r2[e]) / h[e]
                g = G_int * (1.0 if solid[e] else 1 - mem.porosity)
                nodes_m = (n + e - iR, n + e + 1 - iR)
                for a in range(2):
                    for b in range(2):
                        add(nodes_m[a], nodes_m[b], km * (1 if a == b else -1), fC[e] * C_m * mel[a][b])
                        gm = g * mel[a][b]
                        add(nodes_f[a], nodes_f[b], gm, 0.0)
                        add(nodes_m[a], nodes_m[b], gm, 0.0)
                        add(nodes_f[a], nodes_m[b], -gm, 0.0)
                        add(nodes_m[a], nodes_f[b], -gm, 0.0)
        self.K = sp.csc_matrix((Kv, (rows, cols)), shape=(N, N))
        self.M = sp.csc_matrix((Mv, (rows, cols)), shape=(N, N))
        # load per unit incident power
        I = beam_avg(m, r * 1e6) * 1e12
        f = np.zeros(N)
        A_f = np.where(sup, (A_film if absorb == "full" else 0.0), A_film)
        ff = np.zeros(n)
        ff[:-1] += A_f * (m11 * I[:-1] + m12 * I[1:]); ff[1:] += A_f * (m12 * I[:-1] + m22 * I[1:])
        f[:n] = ff
        if absorb == "full":
            for e in range(iR, n - 1):
                a = mem.A_membrane * fC[e]
                f[n + e - iR] += a * (m11[e] * I[e] + m12[e] * I[e + 1])
                f[n + e + 1 - iR] += a * (m12[e] * I[e] + m22[e] * I[e + 1])
        self.f = f
        w = np.zeros(n)
        w[:iR] += h[:iR] * (2 * r1[:iR] + r2[:iR]) / 6; w[1:iR + 1] += h[:iR] * (r1[:iR] + 2 * r2[:iR]) / 6
        self.w = w
        # Dirichlet at the frame for both layers
        self.fixed = [n - 1, N - 1]
        self.free = np.setdiff1d(np.arange(N), self.fixed)
        self.Kff = self.K[self.free][:, self.free].tocsc()
        self.Mff = self.M[self.free][:, self.free].tocsc()

    def hole_mean(self, Tf):
        return float((Tf * self.w).sum() / self.w.sum())

    def _full(self, x):
        T = np.zeros(self.N); T[self.free] = x
        return T

    def steady(self, power_mW=1.0):
        x = spsolve(self.Kff, (self.f * power_mW * 1e-3)[self.free])
        T = self._full(x)
        return T[:self.n], T[self.n:]

    def transient(self, power_mW, pulse_s, n_steps=120, t_first=1e-9):
        f = (self.f * power_mW * 1e-3)[self.free]
        edges = np.concatenate([[0.0], np.geomspace(t_first, pulse_s, n_steps)])
        x = np.zeros(len(self.free))
        for t0, t1 in zip(edges[:-1], edges[1:]):
            dt = t1 - t0
            A = (self.Kff + self.Mff / dt).tocsc()
            x = spsolve(A, self.Mff @ x / dt + f)
        T = self._full(x)
        Tf, Tm = T[:self.n], T[self.n:]
        return dict(centre=float(Tf[0]), mean=self.hole_mean(Tf), edge_f=float(Tf[self.iR]), edge_m=float(Tm[0]))


def calibrate(m, mem, cfg, G_int):
    kf = cfg.k_film_W_mK * cfg.film_t_nm * 1e-9
    s = SheetCoupled(m, mem, cfg.absorb, kf, film_C(m, "MoSe2", False), m.A_mose2, G_int)
    Tf, _ = s.steady(1.0)
    return kf, m.slope_K_per_mW / s.hole_mean(Tf)


def case(m, mem, cfg, kf, eta, G_int, sub, P, tp):
    kappa = kf * (m.graphene_G_ratio if sub == "graphene" else 1.0)
    s = SheetCoupled(m, mem, cfg.absorb, kappa, film_C(m, sub, True), A_total(m, sub), G_int)
    return s.transient(eta * P, tp)


def selftest():
    m, mem = Model(), Membrane()
    for absorb in ("hole", "full"):
        cfg = Config(absorb, "eta")
        kf, eta0 = calibrate_perfect(m, mem, cfg)
        s0 = Sheet(m, mem, absorb, kf, film_C(m, "MoSe2", True), A_total(m, "MoSe2"))
        r0 = s0.transient(eta0 * 9.2, 10e-3, n_steps=120)
        kf1, eta1 = calibrate(m, mem, cfg, 1e12)
        r1 = case(m, mem, cfg, kf1, eta1, 1e12, "MoSe2", 9.2, 10e-3)
        assert abs(eta1 - eta0) / eta0 < 0.01 and abs(r1["mean"] - r0["mean"][-1]) / r0["mean"][-1] < 0.01 \
            and abs(r1["centre"] - r0["centre"][-1]) / r0["centre"][-1] < 0.01, (absorb, eta0, eta1, r0["mean"][-1], r1["mean"])
    print("interface selftest passed: perfect-contact limit matches fem_membrane.Sheet to <1 %")


def nominal():
    out = {}
    m, mem = Model(), Membrane()
    for cname in ("hole/eta", "full/eta"):
        cfg = CONFIGS[cname]; rows = []
        for G in G_VALUES:
            kf, eta = calibrate(m, mem, cfg, G)
            a = case(m, mem, cfg, kf, eta, G, "MoSe2", 9.2, 10e-3)
            b = case(m, mem, cfg, kf, eta, G, "MoSe2", 9.2, 300e-6)
            rows.append(dict(G_MW_m2K=G / 1e6, eta=eta, end10_mean=a["mean"], end300_mean=b["mean"], ratio_mean=b["mean"] / a["mean"],
                             end10_centre=a["centre"], end300_centre=b["centre"], ratio_centre=b["centre"] / a["centre"],
                             jump_edge_K_300us=b["edge_f"] - b["edge_m"]))
        out[cname] = rows
    return out


def monte_carlo(n=60, seed=21):
    rng = np.random.default_rng(seed)
    draws = [sample(rng) for _ in range(n)]
    res = {}
    for cname in ("hole/eta", "full/eta"):
        for G in G_VALUES:
            ratios, ratios_c, diffs, etas = [], [], [], []
            for m, mem, kfilm in draws:
                cfg = replace(CONFIGS[cname], k_film_W_mK=kfilm)
                kf, eta = calibrate(m, mem, cfg, G)
                a = case(m, mem, cfg, kf, eta, G, "MoSe2", 9.2, 10e-3)
                b = case(m, mem, cfg, kf, eta, G, "MoSe2", 9.2, 300e-6)
                ratios.append(b["mean"] / a["mean"]); ratios_c.append(b["centre"] / a["centre"])
                diffs.append(a["mean"] - b["mean"]); etas.append(eta)
            res[f"{cname}|{G/1e6:g}"] = dict(ratio_mean=pct(ratios), ratio_centre=pct(ratios_c), diff_mean_K=pct(diffs), eta=pct(etas))
    return res


def make_figure(nom, mc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
    Gm = np.array(G_VALUES) / 1e6
    cols = {"hole/eta": "#c0392b", "full/eta": "#2b7bba"}
    for cname, col in cols.items():
        y = [mc[f"{cname}|{g:g}"]["ratio_mean"] for g in Gm]
        axs[0].plot(Gm, [v["p50"] for v in y], "-o", color=col, label=f"{cname} (median of draws)")
        axs[0].fill_between(Gm, [v["p05"] for v in y], [v["p95"] for v in y], color=col, alpha=0.15)
        axs[1].plot(Gm, [r["jump_edge_K_300us"] for r in nom[cname]], "-o", color=col, label=cname)
    axs[0].axhline(1, color="0.5", lw=0.8); axs[0].set_xscale("log"); axs[0].set_ylim(0.4, 1.02)
    axs[0].set_xlabel("film-to-membrane interface conductance (MW/m$^2$K)"); axs[0].set_ylabel("end-of-pulse rise, 300 us / 10 ms (hole mean)")
    axs[0].set_title("Pulse-width effect vs interface conductance (5-95 % bands)", fontsize=9.5); axs[0].legend(fontsize=8); axs[0].grid(alpha=0.25)
    axs[1].set_xscale("log"); axs[1].set_xlabel("film-to-membrane interface conductance (MW/m$^2$K)")
    axs[1].set_ylabel("film minus membrane at hole edge, end of 300 us (K)"); axs[1].set_title("Temperature step across the interface (nominal)", fontsize=9.5)
    axs[1].legend(fontsize=8); axs[1].grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(OUT / "fig9_interface.png", dpi=150); plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    selftest()
    nom = nominal()
    mc = monte_carlo()
    with open(OUT / "fem_interface.json", "w") as fh:
        json.dump(dict(G_values_W_m2K=G_VALUES, mesh=MESH, nominal=nom, mc=mc), fh, indent=1)
    make_figure(nom, mc)
    for cname in ("hole/eta", "full/eta"):
        print(f"\n[{cname}] nominal")
        for r in nom[cname]:
            print(f"  G={r['G_MW_m2K']:7.1f} MW/m2K eta={r['eta']:.3f}  10ms mean {r['end10_mean']:.0f} K, 300us {r['end300_mean']:.0f} K, ratio {r['ratio_mean']:.3f} (centre {r['ratio_centre']:.3f})  edge step {r['jump_edge_K_300us']:.1f} K")
        for g in G_VALUES:
            v = mc[f"{cname}|{g/1e6:g}"]
            print(f"  MC G={g/1e6:g}: ratio {v['ratio_mean']['p05']:.2f}/{v['ratio_mean']['p50']:.2f}/{v['ratio_mean']['p95']:.2f}  diff {v['diff_mean_K']['p05']:.0f}/{v['diff_mean_K']['p50']:.0f}/{v['diff_mean_K']['p95']:.0f} K  eta {v['eta']['p50']:.2f}")


if __name__ == "__main__":
    main()
