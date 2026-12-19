"""The Si-C bond itself: projected length by local environment, and the explicit force law.

Most three-coordinated Si in this movie sit next to a hole edge (synthetic-test follow-up,
16 Dec). The Si-C bond is a local quantity, so it is measured separately for three
environments of the Si: no edge atom among its neighbours, one, or two. Si with a Si or an
over-coordinated neighbour are left out.

Length estimates: P (provided coordinates) and G (our Gaussian fits, minus the noise bias of
a mean 2D distance, (s_Si^2 + s_C^2) / (2 r)). The calibration-free ratio to the C-C bond is
also given. The 3D length follows from the projected length and the Si height above its
neighbours (MACE: 0.85 A; geometric estimate from the DFT bond: 0.75 A).

Force law: U(r) = k_SiC / 2 (r - r_SiC)^2, with r_SiC from the data and k_SiC from MACE-MP-0:
the midpoint and half-range of three estimates (breathing scan, springs.py; single-bond
scan, single_bond.py; force matching, forcematch.py).

Usage: python bond.py <data_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from positions import refine_frame  # noqa: E402

R_CUT = 1.95
SIGMA_PX = {0: 1.8, 1: 2.3}
N_BOOT = 500
RNG = np.random.default_rng(3)
ENV = {0: "no edge neighbour", 1: "one edge neighbour", 2: "two edge neighbours"}


def frame_bonds(xy_topo, xy_meas, cls, ok, lo, hi):
    tree = cKDTree(xy_topo)
    pairs = tree.query_pairs(R_CUT, output_type="ndarray")
    coord = np.bincount(pairs.ravel(), minlength=len(xy_topo))
    nb = [[] for _ in xy_topo]
    for a, b in pairs:
        nb[a].append(b); nb[b].append(a)
    inside = np.all((xy_topo > lo) & (xy_topo < hi), axis=1)
    out = {k: [] for k in ENV}
    for i in np.where((cls == 1) & (coord == 3) & inside & ok)[0]:
        n = nb[i]
        if any(cls[j] == 1 or coord[j] > 3 or not ok[j] for j in n):
            continue
        ne = sum(coord[j] < 3 for j in n)
        if ne in out:
            out[ne] += [float(np.linalg.norm(xy_meas[j] - xy_meas[i])) for j in n]
    m = (cls[pairs] == 0).all(1) & (coord[pairs] == 3).all(1) & ok[pairs].all(1) & inside[pairs].all(1)
    cc = np.linalg.norm(xy_meas[pairs[m, 0]] - xy_meas[pairs[m, 1]], axis=1)
    return out, cc


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    scale = json.loads((out_dir / "results" / "baseline.json").read_text())["angstrom_per_pixel"]
    blur = json.loads((out_dir / "results" / "blur.json").read_text())
    s_c, s_si = blur["sigma_G_C_A"], blur["sigma_G_Si_A"]
    mace = json.loads((out_dir / "results" / "mace_si_graphene.json").read_text())
    ks = json.loads((out_dir / "results" / "mace_ks.json").read_text())
    img = np.load(data_dir / "3DStack13-1-exp.npy")[..., 0]
    raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    frames = [raw[k] for k in sorted(raw)]
    lo, hi = 7.0, 512 * scale - 7.0

    per = {"P": [], "G": []}
    for t, f in enumerate(frames):
        cls = f[:, 2].astype(int)
        rc_fit, _, _, ok = refine_frame(img[t], f[:, :2], np.where(cls == 1, SIGMA_PX[1], SIGMA_PX[0]))
        P, G = f[:, :2] * scale, rc_fit * scale
        per["P"].append(frame_bonds(P, P, cls, np.ones(len(P), bool), lo, hi))
        per["G"].append(frame_bonds(P, G, cls, ok, lo, hi))

    bias = {"P": (0.0, 0.0), "G": ((s_si ** 2 + s_c ** 2) / (2 * 1.57), (2 * s_c ** 2) / (2 * 1.42))}
    res = {"environments": ENV}
    for key in ("P", "G"):
        b_sic, b_cc = bias[key]

        def stat(idx):
            cc = np.concatenate([per[key][i][1] for i in idx]).mean() - b_cc
            env = {}
            for e in ENV:
                v = np.concatenate([per[key][i][0][e] for i in idx] + [[]])
                env[e] = v.mean() - b_sic if len(v) else np.nan
            allv = np.concatenate([np.array(per[key][i][0][e]) for i in idx for e in ENV]).mean() - b_sic
            return cc, env, allv
        cc, env, allv = stat(range(len(frames)))
        boots = [stat(RNG.integers(0, len(frames), len(frames))) for _ in range(N_BOOT)]
        r = {"C_C_mean_A": float(cc), "Si_C_all_A": float(allv),
             "Si_C_all_err_A": float(np.std([b[2] for b in boots])),
             "ratio_SiC_CC": float(allv / cc), "ratio_err": float(np.std([b[2] / b[0] for b in boots]))}
        # hold-out: first and second half of the movie, analysed separately
        half = len(frames) // 2
        for name, idx in (("first_half", range(half)), ("second_half", range(half, len(frames)))):
            hc, _, ha = stat(idx)
            hb = [stat(RNG.choice(list(idx), len(idx))) for _ in range(200)]
            r[name] = dict(Si_C_all_A=float(ha), err_A=float(np.std([b[2] for b in hb])),
                           ratio_SiC_CC=float(ha / hc))
        for e in ENV:
            n = sum(len(per[key][i][0][e]) for i in range(len(frames)))
            r[f"env{e}"] = dict(Si_C_A=float(env[e]), err_A=float(np.nanstd([b[1][e] for b in boots])), n_bonds=n)
        res[key] = r

    # 3D length and force law (provided coordinates as the primary estimate)
    rp, rp_err = res["P"]["Si_C_all_A"], res["P"]["Si_C_all_err_A"]
    heights = {"MACE": mace["Si_height_vs_neighbours_A"], "DFT_geometric": 0.75}
    res["Si_C_3D_A"] = {k: float(np.hypot(rp, h)) for k, h in heights.items()}
    r_eq = res["Si_C_3D_A"]["MACE"]
    # three MACE estimates of k(Si-C): breathing scan, single-bond scan, force matching (ratio x k_CC)
    k_est = {"breathing_scan": ks["k_SiC_MACE_3D"]}
    sb, fm = out_dir / "results" / "mace_single_bond.json", out_dir / "results" / "forcematch.json"
    if sb.exists():
        k_est["single_bond_scan"] = json.loads(sb.read_text())["k_SiC_single_bond"]
    if fm.exists():
        k_est["force_matching_ratio_x_kCC"] = json.loads(fm.read_text())["k_ratio_SiC_CC"] * ks["k_CC_MACE"]
    kv = np.array(list(k_est.values()))
    k_mid, k_half = float((kv.max() + kv.min()) / 2), float((kv.max() - kv.min()) / 2)
    res["force_law"] = dict(form="U(r) = k/2 (r - r_eq)^2, F(r) = -k (r - r_eq)",
                            k_SiC_eV_A2=k_mid, k_SiC_range_half_eV_A2=k_half, k_SiC_estimates=k_est,
                            r_eq_A=r_eq, r_eq_err_A=float(rp_err * rp / r_eq),
                            k_CC_MACE_eV_A2=ks["k_CC_MACE"], k_CC_literature_eV_A2=43.8,
                            k_ratio_SiC_CC=k_mid / ks["k_CC_MACE"], k_ratio_range=[float(kv.min() / ks["k_CC_MACE"]),
                                                                                   float(kv.max() / ks["k_CC_MACE"])])
    res["references_A"] = {"MACE_projected": mace["Si_C_projected_A"], "MACE_3D": mace["Si_C_3D_A"],
                           "DFT_Nosraty_2017": 1.762, "Hofer_2018_exp": 1.68, "Hofer_2018_theory": 1.74}
    (out_dir / "results" / "bond.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    for off, key, col, lab in ((-0.08, "P", "#3B82C4", "provided coordinates"), (0.08, "G", "#E8743B", "our Gaussian fits")):
        y = [res[key][f"env{e}"]["Si_C_A"] for e in ENV]
        yerr = [res[key][f"env{e}"]["err_A"] for e in ENV]
        ax[0].errorbar(np.arange(3) + off, y, yerr=yerr, fmt="o", color=col, capsize=3, label=lab)
    ax[0].axhline(mace["Si_C_projected_A"], color="#4CAF7A", ls="--", label="MACE-MP-0 (lone Si)")
    ax[0].axhline(1.42, color="0.5", ls=":", label="C–C bond")
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels([ENV[e] + f"\n(n={res['P'][f'env{e}']['n_bonds']})" for e in ENV], fontsize=8)
    ax[0].set_ylabel("projected Si–C length (Å)"); ax[0].set_title("Si–C bond seen from above, by environment")
    ax[0].legend(fontsize=8)
    r = np.linspace(1.5, 2.1, 200)
    k, req = res["force_law"]["k_SiC_eV_A2"], res["force_law"]["r_eq_A"]
    dk = res["force_law"]["k_SiC_range_half_eV_A2"]
    ax[1].fill_between(r, 0.5 * (k - dk) * (r - req) ** 2, 0.5 * (k + dk) * (r - req) ** 2, color="#E8743B", alpha=0.2)
    ax[1].plot(r, 0.5 * k * (r - req) ** 2, color="#E8743B", label=f"Si–C: k={k:.0f}±{dk:.0f} eV/Å², r_eq={req:.2f} Å")
    rc = np.linspace(1.2, 1.7, 200)
    ax[1].plot(rc, 0.5 * 43.8 * (rc - 1.42) ** 2, color="0.4", label="C–C: k=43.8 eV/Å², r_eq=1.42 Å")
    for name, v, c in (("DFT", 1.762, "k"), ("Hofer exp.", 1.68, "#8E5BB5")):
        ax[1].axvline(v, color=c, ls=":", lw=1); ax[1].text(v + 0.01, 0.95, name, rotation=90, fontsize=7, va="top")
    ax[1].set_ylim(0, 1.1); ax[1].set_xlabel("bond length r (Å)"); ax[1].set_ylabel("U (eV)")
    ax[1].set_title("Explicit bond-stretch law"); ax[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig6_sic_bond.png", dpi=150); plt.close(fig)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
