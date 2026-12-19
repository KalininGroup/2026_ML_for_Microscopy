"""Height from the four BSD quadrants, compared with the AFM.

Physics: two opposite quadrants see different numbers of electrons when the surface is tilted, so each normalised difference
is (to first order) proportional to one slope. Two differences give two slopes; integrating them gives the height.
Unknown: one number, the gain (contrast per unit slope). It is fitted in the height itself, on one half of the AFM field, and
tested on the other half. A free 2 x 2 matrix (gain and rotation of both axes) is fitted only to check the detector orientation. Output: geometry.json and height maps for the figures.
"""
import json
import sys
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter
from fsdata import OUT, QUADS, integrate, level, load, warp

EDGES = [0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 1e9]        # wavelengths in um that separate the detail bands
NAMES = ["0.2-0.4", "0.4-0.8", "0.8-1.6", "1.6-3.2", "3.2-6.4", "> 6.4"]


def differences(q, order=(0, 1, 2, 3)):
    """Normalised differences along the two real axes of the detector, with the mean plane removed.

    The images show that the file names are not compass positions on the picture: SE and SW (and NE and NW) are opposite
    each other, and the azimuths stored with the saved height map (NE 225, NW 45, SE 315, SW 135 degrees) say the same. So (NE+SE)-(NW+SW) and (NE+SW)-(NW+SE) carry the slopes, (SE+SW)-(NE+NW) carries almost nothing.
    """
    ne, nw, se, sw = (q[i] for i in order)
    s = ne + nw + se + sw
    f = lambda a: level(np.clip(a / s, *np.percentile(a / s, [0.02, 99.98])), lines=False)
    return f(ne + se - nw - sw), f(ne + sw - nw - se), f(se + sw - ne - nw)


def basis(d, order=(0, 1, 2, 3), axes=(0, 1)):
    """Four height maps on the SEM grid: each difference integrated once as x slope and once as y slope."""
    dif = differences(d["q"], order)
    z = np.zeros_like(dif[0]); p = (d["px"], d["px"])
    out = []
    for k in axes:
        out += [integrate(dif[k], z, p), integrate(z, dif[k], p)]
    return out


def crop(d, T):
    """Largest rectangle of the AFM image that lies inside the SEM image, away from the borders."""
    _, m = warp(d["se"], T)
    m[:6] = m[-6:] = False; m[:, :6] = m[:, -6:] = False
    r0, r1, c0, c1 = 0, 500, 0, 500
    while not m[r0:r1, c0:c1].all():
        sides = [(~m[r0, c0:c1]).mean(), (~m[r1 - 1, c0:c1]).mean(), (~m[r0:r1, c0]).mean(), (~m[r0:r1, c1 - 1]).mean()]
        k = int(np.argmax(sides))
        r0, r1, c0, c1 = r0 + (k == 0), r1 - (k == 1), c0 + (k == 2), c1 - (k == 3)
    return slice(r0, r1), slice(c0, c1)


def bands(a, px):
    """Split a rectangle into detail bands with the cosine transform; the bands add up to the image."""
    F = dctn(a, norm="ortho")
    h, w = a.shape
    ky = np.arange(h) / (2 * h * px[1]); kx = np.arange(w) / (2 * w * px[0])
    lam = 1 / np.maximum(np.hypot(ky[:, None], kx[None]), 1e-9)
    return np.stack([idctn(F * ((lam >= lo) & (lam < hi)), norm="ortho") for lo, hi in zip(EDGES[:-1], EDGES[1:])])


def prepare(d, T, order=(0, 1, 2, 3), axes=(0, 1), shift=(0, 0)):
    """Everything on the AFM grid, cropped to the common rectangle."""
    T = np.array(T, float).copy(); T[0, 2] += shift[0]; T[1, 2] += shift[1]
    sl = crop(d, T)
    put = lambda a: warp(a, T)[0][sl]
    s = d["q"].sum(0)
    X = [put(b) for b in basis(d, order, axes)]
    return dict(h=d["h"][sl], noise=d["noise"][sl], X=np.stack(X), sum=put(gaussian_filter(s / s.mean(), 1)), sfs=put(d["sfs"]),
                px=d["afm_px"], T=T)


def halves(shape, guard=20):
    h, w = shape
    L, R = slice(0, w // 2 - guard), slice(w // 2 + guard, w)
    U, D = slice(0, h // 2 - guard), slice(h // 2 + guard, h)
    a = slice(None)
    return [((a, L), (a, R)), ((a, R), (a, L)), ((U, a), (D, a)), ((D, a), (U, a))]


def feat(p, reg, keys):
    """Band-split features of one region; levelling is done inside the region, so nothing leaks from outside."""
    f = {}
    for k in keys:
        a = p[k][(slice(None),) * (p[k].ndim - 2) + reg]
        lines = k in ("h", "noise")         # only the AFM has line offsets
        f[k] = bands(level(a, lines), p["px"]) if a.ndim == 2 else np.stack([bands(level(x, lines), p["px"]) for x in a])
    return f


USE = slice(1, None)  # the finest band is mostly noise and is left out of the fits


SHORT, LONG = slice(1, 4), slice(4, 6)   # 0.4-3.2 um, above 3.2 um


def lsq(A, y):
    A = A.reshape(A.shape[0], -1).T
    return np.linalg.solve(A.T @ A, A.T @ y.ravel())


def surface(f, wrong_axes=False):
    """Integral of the two slopes, still without the gain. First difference: up the image (-y); second: to the right (+x)."""
    X = f["X"]                        # X = [first as x slope, first as y slope, second as x slope, second as y slope]
    return X[0] + X[3] if wrong_axes else X[2] - X[1]


def fit(f, wrong_axes=False):
    """The numbers learnt from the training region."""
    h, raw, s = f["h"], surface(f, wrong_axes), f["sum"]
    ratio = lambda a, r: float((a[r] * h[r]).sum() / (a[r] ** 2).sum())
    m = {"wrong": wrong_axes, "gain": ratio(raw, USE), "sfs": ratio(f["sfs"], USE), "sum": ratio(s, USE),
         "M": lsq(f["X"][:, SHORT].sum(1), h[SHORT].sum(0))}
    m["weight"] = np.array([np.clip(ratio(raw, slice(b, b + 1)) / m["gain"], 0, 1) if m["gain"] > 0 else 0 for b in range(len(h))])
    m["both"] = [lsq(np.stack([raw[r].sum(0), s[r].sum(0)]), h[r].sum(0)) for r in (SHORT, LONG)]
    return m


def predict(m, f):
    raw, s = surface(f, m["wrong"]), f["sum"]
    mix = np.zeros_like(raw)
    for r, c in zip((SHORT, LONG), m["both"]):
        mix[r] = c[0] * raw[r] + c[1] * s[r]
    return {"flat": np.zeros_like(raw), "saved reconstruction": f["sfs"], "saved, rescaled": m["sfs"] * f["sfs"],
            "slopes, one gain": m["gain"] * raw, "slopes, damped per band": m["gain"] * m["weight"][:, None, None] * raw,
            "brightness only": m["sum"] * s, "slopes + brightness": mix}


KEYS = ["h", "noise", "X", "sum", "sfs"]


def score(pred, f, mask=None):
    """Sums of squares per band, so that several regions can be added before taking the root."""
    m = np.ones(f["h"].shape[1:], bool) if mask is None else mask
    h = f["h"]
    r = {}
    for k, p in pred.items():
        t, tp = h[USE].sum(0), p[USE].sum(0)
        r[k] = dict(e=[((p[b] - h[b])[m] ** 2).sum() for b in range(len(h))] + [((tp - t)[m] ** 2).sum()],
                    ph=[(p[b] * h[b])[m].sum() for b in range(len(h))] + [(tp * t)[m].sum()],
                    pp=[(p[b][m] ** 2).sum() for b in range(len(h))] + [(tp[m] ** 2).sum()],
                    hh=[(h[b][m] ** 2).sum() for b in range(len(h))] + [(t[m] ** 2).sum()], n=int(m.sum()))
    r["noise"] = dict(e=[(x[m] ** 2).sum() for x in f["noise"]] + [(f["noise"][USE].sum(0)[m] ** 2).sum()], n=int(m.sum()))
    return r


def merge(rs):
    out = {}
    for k in rs[0]:
        n = sum(r[k]["n"] for r in rs)
        S = {q: np.sum([r[k][q] for r in rs], 0) for q in rs[0][k] if q != "n"}
        o = {"rms_nm": (1e3 * np.sqrt(S["e"] / n)).round(2).tolist()}
        if "ph" in S:
            o["corr"] = (S["ph"] / np.sqrt(S["pp"] * S["hh"] + 1e-30)).round(3).tolist()
            o["explained"] = (1 - S["e"] / S["hh"]).round(3).tolist()
        out[k] = o
    return out


def within(p, big=None, wrong=False):
    """Train on one half, test on the other, four ways. `big`: also score without the area around one dominant feature."""
    rs, rs2, ms = [], [], []
    for a, b in halves(p["h"].shape):
        m = fit(feat(p, a, KEYS), wrong); fb = feat(p, b, KEYS)
        pr = predict(m, fb); ms.append(m)
        rs.append(score(pr, fb))
        if big is not None:
            rs2.append(score(pr, fb, ~big[b]))
    return merge(rs), (merge(rs2) if big is not None else None), ms


def describe(M):
    """Slope matrix -> contrast per unit slope and azimuth of each detector axis."""
    S = np.linalg.inv(np.array(M).reshape(2, 2).T)     # rows: difference k = S[k] . (slope_x, slope_y)
    return dict(contrast_per_unit_slope=np.hypot(*S.T).round(3).tolist(), azimuth_deg=np.degrees(np.arctan2(S[:, 1], S[:, 0])).round(1).tolist())


def show(title, r):
    print(f"\n## {title}\n{'rms error in nm':32s}" + "".join(f"{n:>9s}" for n in NAMES) + "   total  explained  corr")
    for k, v in r.items():
        print(f"{k:32s}" + "".join(f"{x:9.2f}" for x in v["rms_nm"]) + (f"{v['explained'][-1]:9.3f}{v['corr'][-1]:8.3f}" if "corr" in v else ""))


def pit_mask(p):
    """The deep inclusion of the brass, with a margin of about 1 um."""
    deep = gaussian_filter(level(p["h"]), 2) < -0.08
    from scipy.ndimage import binary_dilation, label
    L, n = label(deep)
    if not n:
        return None
    big = L == 1 + np.argmax(np.bincount(L.ravel())[1:])
    return binary_dilation(big, iterations=20)


def main():
    reg = json.load(open(f"{OUT}/registration.json"))
    D = {k: load(k) for k in reg}
    P = {k: prepare(D[k], reg[k]["T"]) for k in D}
    res, save = {}, {}
    for k, p in P.items():
        big = pit_mask(p) if k == "brass" else None
        r, r2, ms = within(p, big)
        res[k] = dict(size_um=[p["h"].shape[1] * p["px"][0], p["h"].shape[0] * p["px"][1]], within=r, without_inclusion=r2,
                      detector=[describe(m["M"]) for m in ms], contrast_per_unit_slope=[1 / m["gain"] for m in ms],
                      saved_height_factor=[m["sfs"] for m in ms], brightness_slope_nm_per_percent=[10 * m["sum"] for m in ms])
        show(f"{k}: trained on one half, tested on the other", r)
        if r2:
            show(f"{k}: same, the deep inclusion not counted", r2)
        for q in ("contrast_per_unit_slope", "saved_height_factor", "brightness_slope_nm_per_percent"):
            print(f"  {q}, four training halves:", np.round(res[k][q], 3))
    # whole samples held out
    whole = {k: feat(p, (slice(None), slice(None)), KEYS) for k, p in P.items()}
    models = {k: fit(f) for k, f in whole.items()}
    for k, m in models.items():
        res[k]["whole_field"] = dict(describe(m["M"]), gain=1 / m["gain"], saved_factor=m["sfs"], brightness_nm_per_percent=10 * m["sum"])
        print(k, "whole field:", res[k]["whole_field"])
    res["transfer"] = {}
    for a in P:
        for b in P:
            pr = predict(models[a], whole[b])
            r = merge([score(pr, whole[b])])
            res["transfer"][f"{a} -> {b}"] = r
            if a != b:
                show(f"calibrated on {a}, tested on {b}", r)
    for k in P:
        pr = predict(models[k], whole[k])
        save.update({f"{k}_{n}": v for n, v in dict(h=whole[k]["h"][USE].sum(0), ours=pr["slopes, one gain"][USE].sum(0),
                     sfs=whole[k]["sfs"][USE].sum(0), both=pr["slopes + brightness"][USE].sum(0)).items()})
    # attempts to break the result
    br = {}
    def ours(p, wrong=False):
        r = within(p, wrong=wrong)[0]["slopes, one gain"]
        return dict(explained=r["explained"], corr=r["corr"])
    for k in P:
        o = {"as it is": ours(P[k])}
        for um in (0.2, 0.5, 1, 3):
            o[f"shifted by {um} um"] = ours(prepare(D[k], reg[k]["T"], shift=(um / D[k]["px"], 0)))
        o["quadrant names taken as compass"] = ours(prepare(D[k], reg[k]["T"], axes=(0, 2)), wrong=True)
        o["two quadrants swapped (NE, SE)"] = ours(prepare(D[k], reg[k]["T"], order=(2, 1, 0, 3)))
        o["AFM turned by 180 degrees"] = ours(dict(P[k], h=P[k]["h"][::-1, ::-1], noise=P[k]["noise"][::-1, ::-1]))
        br[k] = o
        print(f"\n## attempts to break it, {k} (height explained, all bands; correlation)")
        for n, v in o.items():
            print(f"{n:45s}{v['explained'][-1]:8.3f}{v['corr'][-1]:8.3f}")
    res["break"] = br
    # third combination: what is left when both slopes are removed
    for k in D:
        d = differences(D[k]["q"])
        res[k]["signal_rms_of_the_three_differences"] = [float(gaussian_filter(x, 2).std()) for x in d]
    res["bands_um"] = NAMES + ["total"]
    json.dump(res, open(f"{OUT}/geometry.json", "w"), indent=1)
    np.savez_compressed(f"{OUT}/geometry.npz", **{k: v.astype("f4") for k, v in save.items()})


if __name__ == "__main__":
    main()
