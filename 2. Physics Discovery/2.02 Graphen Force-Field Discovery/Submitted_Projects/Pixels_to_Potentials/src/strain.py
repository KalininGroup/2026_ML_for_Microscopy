"""Average push (static strain field) around substitutional Si.

For every three-coordinated Si in every frame, the in-plane distances to the surrounding C
atoms are grouped into graphene neighbour shells. The same is done around C atoms far from
any Si (control). The displacement of shell n is

    u_n = <r_n around Si> - <r_n around control C>

so lattice-scale errors and most estimator biases cancel. Two coordinate sets are used:
P (provided) and G (our Gaussian fits, src/positions.py). For G, the remaining noise bias of
a mean distance, (s_centre^2 + s_neighbour^2) / (2 r), is removed using the bootstrap
precisions from results/blur.json. Error bars come from bootstrap over frames.

Usage: python strain.py <data_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from positions import refine_frame  # noqa: E402

R_CUT = 1.95
SIGMA_PX = {0: 1.8, 1: 2.3}
# ideal graphene neighbour shells (multiples of a_cc = 1.42 A) and bin edges in A
SHELLS = np.array([1.0, np.sqrt(3), 2.0, np.sqrt(7), 3.0, 2 * np.sqrt(3), np.sqrt(13)]) * 1.42
EDGES = np.concatenate([[1.15], (SHELLS[:-1] + SHELLS[1:]) / 2, [SHELLS[-1] + 0.2]])
CONTROL_MIN_DIST = 6.0     # control C atoms at least this far from any Si (A)
N_BOOT = 300
RNG = np.random.default_rng(0)


def shell_index(d, r):
    """Neighbour shell (0-6) from bond-graph distance d and topology distance r (A); -1 if none.

    In perfect graphene: d=1 -> shell 1, d=2 -> 2, d=3 -> 3 (2a) or 4 (sqrt7 a), d=4 -> 5 (3a)
    or 6 (2 sqrt3 a), d=5 -> 7 (sqrt13 a). Using the graph avoids assigning pushed atoms
    to the wrong shell by distance alone (shell-2 atoms around Si sit close to the 2-3 midpoint).
    """
    out = np.full(len(d), -1)
    out[d == 1] = 0
    out[d == 2] = 1
    out[(d == 3) & (r < 3.3)] = 2
    out[(d == 3) & (r >= 3.3)] = 3
    out[(d == 4) & (r < 4.59)] = 4
    out[(d == 4) & (r >= 4.59)] = 5
    out[(d == 5) & (r < 5.6)] = 6
    return out


def per_frame_shells(xy_topo, xy_meas, cls, ok, scale, by_graph=True):
    """Shell distances around Si and control C. Shells are assigned on the provided-coordinate
    topology: by bond-graph distance (default) or by distance bins (by_graph=False)."""
    tree = cKDTree(xy_topo)
    pairs = tree.query_pairs(R_CUT, output_type="ndarray")
    coord = np.bincount(pairs.ravel(), minlength=len(xy_topo))
    inside = np.all((xy_topo > 8 * scale + 5) & (xy_topo < 512 * scale - 8 * scale - 5), axis=1)
    centre_si = np.where((cls == 1) & (coord == 3) & ok & inside)[0]
    if (cls == 1).any():
        dsi, _ = cKDTree(xy_topo[cls == 1]).query(xy_topo)
    else:
        dsi = np.full(len(xy_topo), np.inf)
    centre_c = np.where((cls == 0) & (coord == 3) & ok & inside & (dsi > CONTROL_MIN_DIST))[0]
    centre_c = centre_c[:: max(1, len(centre_c) // 150)]   # subsample controls for speed
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy_topo),) * 2)
    out = {}
    for name, centres in (("si", centre_si), ("c", centre_c)):
        sums = np.zeros((len(SHELLS), 2))
        if len(centres) == 0:
            out[name] = sums
            continue
        gd = dijkstra(graph, directed=False, unweighted=True, indices=centres, limit=5.5) if by_graph else None
        for n, i in enumerate(centres):
            idx = np.array(tree.query_ball_point(xy_topo[i], 6.0))
            idx = idx[(idx != i) & (cls[idx] == 0) & ok[idx] & (coord[idx] == 3)]
            rt = np.linalg.norm(xy_topo[idx] - xy_topo[i], axis=1)
            rm = np.linalg.norm(xy_meas[idx] - xy_meas[i], axis=1)
            b = shell_index(gd[n, idx], rt) if by_graph else np.digitize(rt, EDGES) - 1
            for k in range(len(SHELLS)):
                m = b == k
                sums[k] += [rm[m].sum(), m.sum()]
        out[name] = sums
    return out


def displacements(frames_stats, idx):
    s = sum(frames_stats[i]["si"] for i in idx)
    c = sum(frames_stats[i]["c"] for i in idx)
    return s[:, 0] / s[:, 1] - c[:, 0] / c[:, 1], s[:, 1], c[:, 1]


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    scale = json.loads((out_dir / "results" / "baseline.json").read_text())["angstrom_per_pixel"]
    blur = json.loads((out_dir / "results" / "blur.json").read_text())
    s_c, s_si = blur["sigma_G_C_A"], blur["sigma_G_Si_A"]
    img = np.load(data_dir / "3DStack13-1-exp.npy")[..., 0]
    raw = np.load(data_dir / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    frames = [raw[k] for k in sorted(raw)]

    stats = {"P": [], "G": [], "P_distance_bins": []}
    for t, f in enumerate(frames):
        cls = f[:, 2].astype(int)
        rc_fit, _, _, ok = refine_frame(img[t], f[:, :2], np.where(cls == 1, SIGMA_PX[1], SIGMA_PX[0]))
        P, G = f[:, :2] * scale, rc_fit * scale
        stats["P"].append(per_frame_shells(P, P, cls, ok, scale))
        stats["G"].append(per_frame_shells(P, G, cls, ok, scale))
        stats["P_distance_bins"].append(per_frame_shells(P, P, cls, ok, scale, by_graph=False))

    all_idx = np.arange(len(frames))
    res = {"shell_ideal_A": SHELLS.tolist()}
    for key in ("P", "G", "P_distance_bins"):
        u, n_si, n_c = displacements(stats[key], all_idx)
        boot = np.array([displacements(stats[key], RNG.integers(0, len(frames), len(frames)))[0]
                         for _ in range(N_BOOT)])
        if key == "G":
            # noise bias of a mean 2D distance: around Si the centre error is s_si, around C it is s_c
            u = u - (s_si ** 2 - s_c ** 2) / (2 * SHELLS)
            boot = boot - (s_si ** 2 - s_c ** 2) / (2 * SHELLS)
        res[key] = dict(u_A=u.tolist(), err_A=boot.std(0).tolist(), n_si_pairs=n_si.astype(int).tolist(),
                        n_control_pairs=n_c.astype(int).tolist())
        # hold-out consistency: first half vs second half of the movie
        corr = (s_si ** 2 - s_c ** 2) / (2 * SHELLS) if key == "G" else 0.0
        res[key]["u_first_half_A"] = (displacements(stats[key], all_idx[:25])[0] - corr).tolist()
        res[key]["u_second_half_A"] = (displacements(stats[key], all_idx[25:])[0] - corr).tolist()
    (out_dir / "results" / "strain.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for key, col, lab, off in (("P", "#3B82C4", "provided coordinates", -0.03), ("G", "#E8743B", "our Gaussian fits", 0.03)):
        ax.errorbar(SHELLS + off, res[key]["u_A"], yerr=res[key]["err_A"], fmt="o", color=col, capsize=3, label=lab)
    ax.plot(SHELLS, res["P_distance_bins"]["u_A"], "x", color="0.55", ms=7,
            label="provided, shells sorted by distance only")
    mace_file = out_dir / "results" / "mace_si_graphene.json"
    if mace_file.exists():
        sp = out_dir / "results" / "springs.json"
        if sp.exists():
            mm = json.loads(sp.read_text())["MACE"]["shells_A"]
            m = {str(i + 1): v for i, v in enumerate(mm)}
        else:
            m = json.loads(mace_file.read_text())["shell_displacements_A"]
        ks = sorted(m, key=int)
        ax.plot(SHELLS[[int(k) - 1 for k in ks]], [m[k] for k in ks], "s", color="#4CAF7A", ms=8,
                mfc="none", mew=2, label="MACE-MP-0, lone Si in perfect graphene")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("ideal distance from Si (Å)")
    ax.set_ylabel("average outward push u (Å)")
    ax.set_title("Average push around three-coordinated Si\n(beyond the first ring: set by nearby hole edges, method-dependent)",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.set_size_inches(10, 4.2)
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig4_push_profile.png", dpi=150); plt.close(fig)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
