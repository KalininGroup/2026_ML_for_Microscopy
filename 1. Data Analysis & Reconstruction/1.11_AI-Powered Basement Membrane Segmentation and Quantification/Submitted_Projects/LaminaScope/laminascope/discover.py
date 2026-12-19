"""Pattern discovery: let the measured membrane sort itself into groups, without telling it what to find.

The membrane is cut into short windows. Each window gets a description (thickness, how even it is, how
curved, how many layers, how clear its boundaries are, and the shape of the grey profile across it). The
windows are then clustered, and those that fit no group well are listed as outliers. A cluster is a
statistical grouping, not a diagnosis: it says "these stretches look alike", and a person decides whether
that likeness is biology, section angle or image quality.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .analysis import ImageResult
from .config import Params

N_PROFILE = 12
DESCRIBED = ["thickness_nm", "thickness_cv", "abs_curvature", "tortuosity", "layers", "boundary_clarity",
             "membrane_sides", "band_contrast", "resolved_fraction"]
# How clearly a stretch was seen says something about the picture, not about the membrane: these are
# recorded for every window but do not take part in the grouping.
QUALITY = ("boundary_clarity", "membrane_sides", "resolved_fraction")
SHAPE = [f for f in DESCRIBED if f not in QUALITY]
NICE = {"thickness_nm": "thickness", "thickness_cv": "thickness unevenness", "abs_curvature": "curvature",
        "tortuosity": "tortuosity", "layers": "number of layers", "boundary_clarity": "boundary clarity",
        "membrane_sides": "sides bounded by a cell membrane", "band_contrast": "band darkness",
        "resolved_fraction": "share measured"}


@dataclass
class Discovery:
    windows: pd.DataFrame            # one row per window: position, features, cluster, outlier_score, pc1, pc2
    clusters: list[dict]             # id, n, share, description, exemplar window index
    n_clusters: int
    silhouette: float
    note: str
    stability: float = float("nan")   # agreement of the grouping when a fifth of the windows is left out


def window_features(results: list[ImageResult], p: Params) -> pd.DataFrame:
    rows = []
    for r in results:
        for rb in r.ribbons:
            path = rb.path
            ds = max(path.step_nm, 1e-6)
            w = max(3, int(round(p.window_nm / ds)))
            geo = rb.extra
            for a in range(0, len(path.yx) - w + 1, w):
                b = a + w
                th = rb.thickness_nm[a:b]
                ok = np.isfinite(th)
                if ok.mean() < 0.5:
                    continue                                   # not enough of this window was measured
                med = float(np.median(th[ok]))
                left, right = np.nanmedian(rb.left_nm[a:b]), np.nanmedian(rb.right_nm[a:b])
                # grey profile across the band, on a width-normalised axis from -1.5 to 1.5 band half-widths
                centre, half = 0.5 * (left + right), max(0.5 * (right - left), 5.0)
                u = np.linspace(-1.5, 1.5, N_PROFILE)
                prof = np.interp(centre + u * half, rb.t_nm, rb.smooth[a:b][ok].mean(0))
                bg = float(np.mean(prof[[0, 1, -2, -1]]))
                core = float(np.mean(prof[N_PROFILE // 2 - 2:N_PROFILE // 2 + 2]))
                prof = (prof - prof.mean()) / (prof.std() + 1e-6)
                m = (a + b) // 2
                row = {"image": r.name, "slice": r.slice, "path_id": path.id, "s_nm": float(path.s_nm[m]),
                       "y_px": float(path.yx[m, 0]), "x_px": float(path.yx[m, 1]), "px_nm": r.px_nm,
                       "thickness_nm": med, "thickness_cv": float(np.std(th[ok]) / max(med, 1e-6)),
                       "abs_curvature": float(np.mean(np.abs(geo["curvature"][a:b]))),
                       "tortuosity": float(np.max(geo["tortuosity"][a:b])),
                       "layers": float(np.mean(geo["layers"][a:b])),
                       "boundary_clarity": float(np.median(np.minimum(rb.left_z[a:b], rb.right_z[a:b]))),
                       "membrane_sides": float(np.mean(rb.left_kind[a:b] == 1) + np.mean(rb.right_kind[a:b] == 1)),
                       "band_contrast": bg - core, "resolved_fraction": float(ok.mean())}
                for k in range(N_PROFILE):
                    row[f"profile_{k}"] = float(prof[k])
                rows.append(row)
    return pd.DataFrame(rows)


def window_groups(windows: pd.DataFrame, res: ImageResult, window_nm: float) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Spread the group of each window back over the trace points it covers, for one measured image.

    Returns {path id: (group per point, -1 where the point is in no window; outlier per point)}. A window
    whose centre no longer lies on its trace (the image was measured again since) is left out."""
    if not len(windows) or "cluster" not in windows:
        return {}
    here = windows[(windows["image"] == res.name) & (windows["slice"] == res.slice)]
    out = {}
    for rb in res.ribbons:
        path = rb.path
        g = here[here["path_id"] == path.id]
        if not len(g):
            continue
        n = len(path.yx)
        w = max(3, int(round(window_nm / max(path.step_nm, 1e-6))))
        cluster, outlier = np.full(n, -1, int), np.zeros(n, bool)
        for _, row in g.iterrows():
            d2 = (path.yx[:, 0] - row["y_px"]) ** 2 + (path.yx[:, 1] - row["x_px"]) ** 2
            m = int(np.argmin(d2))
            if d2[m] > 2.0:
                continue
            a = max(0, m - w // 2)
            cluster[a:a + w] = int(row["cluster"])
            outlier[a:a + w] = bool(row["outlier"])
        if (cluster >= 0).any():
            out[path.id] = (cluster, outlier)
    return out


def discover(results: list[ImageResult], p: Params | None = None, seed: int = 0,
             windows: pd.DataFrame | None = None) -> Discovery:
    """``windows`` lets a caller pass window features computed earlier (a whole data set); otherwise they
    are computed from ``results``."""
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import silhouette_score

    p = p or Params()
    win = windows.reset_index(drop=True) if windows is not None else window_features(results, p)
    if len(win) < 12:
        return Discovery(win, [], 0, float("nan"),
                         f"only {len(win)} measurable windows of {p.window_nm:.0f} nm: too few to look for patterns")
    cols = SHAPE + [f"profile_{k}" for k in range(N_PROFILE)]
    X = win[cols].to_numpy(float).copy()
    X[:, 0] = np.log(np.maximum(X[:, 0], 1.0))                 # thickness on a ratio scale
    med = np.median(X, 0)
    mad = 1.4826 * np.median(np.abs(X - med), 0)
    mad[mad < 1e-6] = np.std(X, 0)[mad < 1e-6] + 1e-6
    Z = np.clip((X - med) / mad, -6, 6)
    Z[:, len(SHAPE):] *= 0.5                               # twelve profile points should not outvote nine descriptors
    n_comp = int(min(6, Z.shape[1], len(Z) - 1))
    pcs = PCA(n_components=n_comp, random_state=seed).fit_transform(Z)
    best = (-1.0, 1, np.zeros(len(Z), int))
    warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
    for k in range(2, min(p.max_clusters, len(Z) // 6) + 1):
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(pcs)
        if np.bincount(lab).min() < 3:
            continue
        sil = float(silhouette_score(pcs, lab))
        if sil > best[0]:
            best = (sil, k, lab)
    sil, k, lab = best
    note = ""
    if sil < 0.25:
        note = (f"The windows do not fall into clearly separate groups (silhouette {sil:.2f}; above about 0.5 "
                "would be clear). Read the groups as a convenient split of a continuum.")
    # are the groups still there when a fifth of the windows is left out?
    stability = float("nan")
    if k >= 2 and len(Z) >= 30:
        from sklearn.metrics import adjusted_rand_score
        rng = np.random.default_rng(seed)
        ari = []
        for r in range(8):
            sub = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
            lab2 = KMeans(n_clusters=k, n_init=5, random_state=seed + 1 + r).fit_predict(pcs[sub])
            ari.append(adjusted_rand_score(lab[sub], lab2))
        stability = float(np.mean(ari))
        if stability < 0.6:
            note += (f" The grouping changes when some windows are left out (stability {stability:.2f}; 1 = "
                     "identical): do not read much into which group a stretch falls in.")
    iso = IsolationForest(n_estimators=200, contamination=p.outlier_fraction, random_state=seed).fit(Z)
    win = win.copy()
    win["cluster"] = lab
    win["outlier_score"] = -iso.score_samples(Z)
    win["outlier"] = iso.predict(Z) == -1
    win["pc1"], win["pc2"] = pcs[:, 0], pcs[:, 1] if n_comp > 1 else 0.0
    zdf = pd.DataFrame(Z[:, :len(SHAPE)], columns=SHAPE)
    clusters = []
    for c in range(k):
        m = lab == c
        dev = zdf[m].median()
        top = dev.abs().sort_values(ascending=False)
        parts = [f"{'higher' if dev[f] > 0 else 'lower'} {NICE[f]}" for f in top.index[:3] if abs(dev[f]) >= 0.5]
        centre = pcs[m].mean(0)
        ex = int(np.nonzero(m)[0][np.argmin(((pcs[m] - centre) ** 2).sum(1))])
        top_image = win.loc[m, "image"].value_counts(normalize=True)
        clusters.append({"id": c, "n": int(m.sum()), "share_pct": float(100.0 * m.mean()),
                         "top_image": str(top_image.index[0]), "top_image_share_pct": float(100.0 * top_image.iloc[0]),
                         "description": ", ".join(parts) if parts else "close to the overall median",
                         "thickness_median_nm": float(win.loc[m, "thickness_nm"].median()),
                         "medians": {f: float(win.loc[m, f].median()) for f in SHAPE},
                         "deviation": {f: float(dev[f]) for f in SHAPE},
                         "exemplar": ex, "images": int(win.loc[m, "image"].nunique())})
    if win["px_nm"].nunique() > 1:
        note += (" Images of different magnification were pooled: boundary clarity and profile shape depend on "
                 "pixel size, so check that a group is not simply one magnification.")
    n_img = win["image"].nunique()
    for cl in clusters:
        if n_img >= 3 and cl["top_image_share_pct"] >= 80 and cl["n"] >= 5:
            note += (f" Group {cl['id'] + 1} comes almost entirely from one image ({cl['top_image']}): it may "
                     "describe that image (its magnification, contrast or cut) and not a kind of membrane.")
    d = Discovery(win, clusters, k, sil, note.strip())
    d.stability = stability
    return d
