"""Observed projected Si-C lengths by coordination and C-C strain vs distance from Si."""
import numpy as np, json
from scipy.spatial import cKDTree
from common import load, PX

S, F = load()
RB = 1.9  # bond cutoff Å
bins = np.array([0, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 12.0])

def analyse(idx):
    sic = {}; cc_all = []; strain = [[] for _ in range(len(bins) - 1)]
    for t in idx:
        xy = F[t][:, :2] * PX; cl = F[t][:, 2].astype(int); tr = cKDTree(xy)
        pairs = np.array(sorted(tr.query_pairs(RB)))
        cc = pairs[(cl[pairs[:, 0]] == 0) & (cl[pairs[:, 1]] == 0)]
        L = np.linalg.norm(xy[cc[:, 0]] - xy[cc[:, 1]], axis=1); cc_all.append(L)
        mid = 0.5 * (xy[cc[:, 0]] + xy[cc[:, 1]])
        si = np.where(cl == 1)[0]
        for k in si:
            nb = [n for n in tr.query_ball_point(xy[k], RB) if n != k and cl[n] == 0]
            sic.setdefault(len(nb), []).extend(np.linalg.norm(xy[nb] - xy[k], axis=1))
            if len(nb) == 3:  # substitutional-like Si
                # skip bonds that are nearer to another Si
                dm = np.linalg.norm(mid - xy[k], axis=1)
                dother = cKDTree(xy[si]).query(mid)[0]
                use = dm <= dother + 1e-9
                b = np.digitize(dm[use], bins) - 1
                for bi, l in zip(b, L[use]):
                    if 0 <= bi < len(strain): strain[bi].append(l)
    cc0 = np.median(np.concatenate(cc_all))
    out = {"cc_median": cc0,
           "sic_by_cn": {int(c): (float(np.median(v)), float(np.std(v)), len(v)) for c, v in sorted(sic.items()) if c > 0},
           "strain": [(float(bins[i]), float(bins[i+1]), float(np.mean(s) / cc0 - 1) if s else None,
                       float(np.std(s) / np.sqrt(len(s)) / cc0) if s else None, len(s)) for i, s in enumerate(strain)]}
    return out

res = {"train_0-39": analyse(range(40)), "test_40-49": analyse(range(40, 50))}
for k, v in res.items():
    print(k, "C-C median %.3f Å" % v["cc_median"])
    for c, (m, s, n) in v["sic_by_cn"].items(): print(f"   Si CN{c}: Si-C proj median {m:.3f} sd {s:.3f} n {n}  ratio to C-C {m/v['cc_median']:.3f}")
    for lo, hi, e, se, n in v["strain"]: print(f"   C-C bonds {lo:4.1f}-{hi:4.1f} Å from Si(CN3): strain {e*100 if e is not None else float('nan'):+.2f} ± {se*100 if se else float('nan'):.2f} %  n {n}")
json.dump(res, open("data_strain.json", "w"), indent=1)
