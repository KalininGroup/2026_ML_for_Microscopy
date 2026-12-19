"""Scene type first: does an alarm level that depends on the first 103 lines beat one level for all scans?

Run from the repo root: F:/Anaconda/envs/microhack/python.exe results/track_a/e2_scene_level.py   (about 1 min)
Scores: the stored model's curves in ../HackathonNSF_ext/copilot_data/n1/stored.npz. No refit, official val not looked at.
Descriptors per scan from lines 0-102 (clean in every official scan): medians and spreads of stored measurements, no
scene names. A shallow regression tree groups the held-back clean scans by their final score; each group gets its own
level = the quantile of its clean scans; the quantile is set so that 5 % of all clean scans alarm (official mix: weight
0.82 analytic, 0.18 sparse as a stand-in for image-based scenes). "5-fold": the false-alarm rate on clean scans that set
neither groups nor levels. Pass mark set beforehand: more than 8 fewer misses on tune than one level at the same rate,
and the official train split's clean image-based scans do not alarm more than with one level.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # noqa: F401  first: sets the DLL folder

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from copilot.features.build import DATA, load
from d4_features import descriptors

def wq(x, w, q):
    """Weighted quantile."""
    o = np.argsort(x)
    return x[o][min(np.searchsorted(np.cumsum(w[o]) / w.sum(), q), len(x) - 1)]


def make(D, z, w, leaves):
    """Groups and levels with 5 % weighted false alarms on the given clean scans."""
    tree = DecisionTreeRegressor(max_leaf_nodes=leaves, min_samples_leaf=100, random_state=0) if leaves > 1 else None
    leaf = tree.fit(D, z, w).apply(D) if tree else np.zeros(len(z), int)
    return tree, {k: np.nextafter(wq(z[leaf == k], w[leaf == k], 0.95), 99) for k in np.unique(leaf)}


def level(m, D):
    tree, lev = m
    return np.array([lev[k] for k in (tree.apply(D) if tree else np.zeros(len(D), int))])


logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
S = np.load(DATA / "n1" / "stored.npz")
D, L = {}, {}
for name in ("clean_calib", "clean_sparse", "tune", "tune_sparse"):
    F, _, lab = load(name)
    if name.startswith("clean"):
        F, lab = F[len(lab) // 2:], lab[len(lab) // 2:]
    assert [x["scan_id"] for x in lab] == list(S[f"{name}_ids"])
    D[name], L[name] = np.array([descriptors(f, x["pixel_size_nm"]) for f, x in zip(F, lab)]), lab
with np.load(DATA / "n1" / "official_train.npz") as a:
    L["off"] = json.loads(str(a["labels"]))
    D["off"] = np.array([descriptors(a[f"F{i}"], x["pixel_size_nm"]) for i, x in enumerate(L["off"])])
z_off = logit(S["train_clean_p"])
img = np.array([x["sample_source"] != "analytic" for x in L["off"]])
Dc, z = np.r_[D["clean_calib"], D["clean_sparse"]], logit(np.r_[S["clean_calib_p"], S["clean_sparse_p"]])
w = np.r_[np.full(1500, 0.82 / 1500), np.full(750, 0.18 / 750)]
fold = np.random.default_rng(0).permutation(len(z)) % 5
for leaves in (1, 2, 4, 8):
    out = np.zeros(len(z), bool)
    for f in range(5):
        t = fold != f
        out[~t] = z[~t] >= level(make(Dc[t], z[t], w[t], leaves), Dc[~t])
    m = make(Dc, z, w, leaves)
    print(f"\n{leaves} level(s) {sorted(round(float(1 / (1 + np.exp(-v))), 3) for v in m[1].values())}; 5-fold clean alarms: "
          f"analytic {out[:1500].mean():.3f}, sparse {out[1500:].mean():.3f}, weighted {(out * w).sum() / w.sum():.3f}")
    lo = level(m, D["off"])
    print(f"   official train clean: analytic {(z_off >= lo)[~img].sum()}/{(~img).sum()}, image-based {(z_off >= lo)[img].sum()}/3; "
          f"image-based scores {np.round(S['train_clean_p'][img], 3)} levels {np.round(1 / (1 + np.exp(-lo[img])), 3)}")
    for name in ("tune", "tune_sparse"):
        P, lab = logit(S[f"{name}_p"]), L[name]
        cls, on = np.array([x["degradation_class"] for x in lab]), np.array([x["onset_line"] for x in lab])
        tau = level(m, D[name])
        hit = np.where(P[:, -1] >= tau, np.argmax(P >= tau[:, None], axis=1), -1)
        d = cls > 0
        cost = np.where(hit >= on, hit - on, 1024 - on)[d]
        print(f"   {name:11} FAR {(hit[~d] >= 0).mean():.3f} missed {(hit[d] < 0).sum():3d} {[int((hit[cls == c] < 0).sum()) for c in (1, 2, 3, 4)]} "
              f"premature {(d & (hit >= 0) & (hit < on)).sum():2d} cost median {np.median(cost):5.1f} mean {cost.mean():5.1f}")

# Optimistic bound: how the 5 % is shared among groups is chosen on tune + tune_sparse themselves (cost per scan, official
# mix weights) by a price per false alarm. If even this gains little, better levels cannot help. "5-fold" is honest:
# groups, shares and levels are chosen without the scans that are counted.
print("\nShare of the 5 % among groups chosen for the lowest cost")
Dt = np.r_[D["tune"], D["tune_sparse"]]
Pt = np.r_[logit(S["tune_p"]), logit(S["tune_sparse_p"])]
lab = L["tune"] + L["tune_sparse"]
cls, on = np.array([x["degradation_class"] for x in lab]), np.array([x["onset_line"] for x in lab])
d, sparse = cls > 0, np.arange(1200) >= 600
wt = np.where(sparse, 0.18, 0.82)
grid = logit(np.r_[np.linspace(0.02, 0.9, 45), np.linspace(0.91, 0.995, 35)])
cost = np.empty((1200, grid.size))
miss = np.empty((1200, grid.size), bool)
for j, t in enumerate(grid):
    hit = np.where(Pt[:, -1] >= t, np.argmax(Pt >= t, axis=1), -1)
    cost[:, j], miss[:, j] = np.where(hit >= on, hit - on, 1024 - on), hit < 0
alarm = z[:, None] >= grid


def shares(leaf_c, wc, al, leaf_t, wd, co):
    """Level index per group: lowest damaged cost with at most 5 % weighted clean alarms."""
    ks = np.unique(leaf_c)
    fa = np.array([(al[leaf_c == k] * wc[leaf_c == k, None]).sum(0) for k in ks]) / wc.sum()
    c = np.array([(co[leaf_t == k] * wd[leaf_t == k, None]).sum(0) for k in ks]) / wd.sum()
    for price in np.geomspace(1, 1e5, 400):
        j = np.argmin(c + price * fa, axis=1)
        if fa[np.arange(len(ks)), j].sum() <= 0.05:
            break
    return dict(zip(ks, j))


ft = np.random.default_rng(1).permutation(1200) % 5
for leaves in (1, 2, 4, 8):
    for honest in (False, True):
        jt, jc = np.zeros(1200, int), np.zeros(len(z), int)
        for f in range(5) if honest else (-1,):
            a, b = fold != f, ft != f
            tree = DecisionTreeRegressor(max_leaf_nodes=max(leaves, 2), min_samples_leaf=100, random_state=0).fit(Dc[a], z[a], w[a])
            gc, gt = (tree.apply(Dc), tree.apply(Dt)) if leaves > 1 else (np.zeros(len(z), int), np.zeros(1200, int))
            lev = shares(gc[a], w[a], alarm[a], gt[b & d], wt[b & d], cost[b & d])
            selc, selt = (~a, ~b) if honest else (a, b)
            jc[selc] = [lev[k] for k in gc[selc]]
            jt[selt] = [lev[k] for k in gt[selt]]
        i = np.arange(1200)
        c, mi = cost[i, jt], miss[i, jt]
        print(f"{leaves} group(s) {'5-fold ' if honest else 'optimistic'}: clean alarms {(alarm[np.arange(len(z)), jc] * w).sum() / w.sum():.3f}; tune missed "
              f"{mi[d & ~sparse].sum()} mean cost {c[d & ~sparse].mean():.1f}; tune_sparse missed {mi[d & sparse].sum()} mean cost {c[d & sparse].mean():.1f}")
