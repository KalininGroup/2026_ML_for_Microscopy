"""Do holes grow next to Si?  Hole-edge C atoms (fewer than 3 neighbours at ~1 bond) are followed over the next K frames.
'Lost' = no atom within 0.4 bond of the drift-corrected position in all of the next K frames.
Compare edge C bonded to a Si (any Si within 1.3 bonds) with edge C with no Si within 3 bonds.
Also: of all persistent losses anywhere, what share sits next to a Si, vs the share of atoms next to a Si."""
import json, sys, numpy as np
from scipy.spatial import cKDTree
from scipy.stats import fisher_exact
L = np.load('coords_corrected.npy', allow_pickle=True)[()]; ks = sorted(L); a = json.load(open('scale.json'))['cc_px']
K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
def shift(p0, p1):
    d, j = cKDTree(p1).query(p0); m = d < 0.3 * a; return np.median(p1[j[m]] - p0[m], 0)
rows = []
for f in range(len(ks) - K):
    A = L[ks[f]]; p = A[:, :2]; c = A[:, 2].astype(int); t = cKDTree(p)
    nb = t.query_ball_point(p, 1.3 * a)
    deg = np.array([sum(1 for j in l if j != i and np.linalg.norm(p[j] - p[i]) > 0.7 * a) for i, l in enumerate(nb)])
    si = np.nonzero(c == 1)[0]
    dsi = cKDTree(p[si]).query(p)[0] / a if len(si) else np.full(len(p), 99.)
    lost = np.ones(len(p), bool)
    for g in range(f + 1, f + 1 + K):
        Pn = L[ks[g]][:, :2]; lost &= cKDTree(Pn).query(p + shift(p, Pn))[0] > 0.4 * a
    inside = (p[:, 0] > 2 * a) & (p[:, 0] < 512 - 2 * a) & (p[:, 1] > 2 * a) & (p[:, 1] < 512 - 2 * a)
    for i in np.nonzero((c == 0) & inside)[0]:
        rows.append((f, deg[i], dsi[i], lost[i]))
R = np.array(rows, dtype=float)
edge = R[:, 1] < 3; nearSi = R[:, 2] < 1.3; farSi = R[:, 2] > 3
def tab(m):
    n = int(m.sum()); k = int(R[m, 3].sum()); return dict(n_atom_frames=n, lost=k, rate=k / max(n, 1))
e_si, e_far = tab(edge & nearSi), tab(edge & farSi)
odds, p = fisher_exact([[e_si['lost'], e_si['n_atom_frames'] - e_si['lost']], [e_far['lost'], e_far['n_atom_frames'] - e_far['lost']]])
allL = R[:, 3] == 1
out = dict(K=K, edge_C_bonded_to_Si=e_si, edge_C_no_Si_within_3=e_far, rate_ratio=e_si['rate'] / max(e_far['rate'], 1e-12), fisher_p=float(p),
           share_of_losses_next_to_Si=float(np.mean(R[allL, 2] < 1.3)), share_of_atoms_next_to_Si=float(np.mean(R[:, 2] < 1.3)),
           share_of_edge_losses_next_to_Si=float(np.mean(R[allL & edge, 2] < 1.3)), share_of_edge_atoms_next_to_Si=float(np.mean(R[edge, 2] < 1.3)))
print(json.dumps(out, indent=1)); json.dump(out, open(f'e3_edge_K{K}.json', 'w'), indent=1)
