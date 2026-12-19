"""What is each object, how sure is it, and which channels say so.

Every object starts from a physical reading of the fast images (prior, worth one vote). An element map or a slow measurement then gives a direct
answer for some objects, and each direct answer votes for the objects that look alike (Gaussian similarity of the fast-image numbers).
Certainty = share of the votes for the winning class. Three places in the physics:
- solid metal (element maps with structure): composition names the object, dark spots are defects;
- light film on a heavier ground (no structure in the maps, or no maps): electrons come mostly from the ground, so dark = more film above it
  (island, or a torn bit when the contrast is strong and the sides are steep), bright = less film (hole, low area);
- the difference of the detector quadrants follows the slope, not the material.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage import filters
from describe import NAMES, rings, crop

FILM = ["island", "bit", "hole", "hill", "low area", "thick area", "no relief"]
VOTES_PRIOR, VOTES_OWN = 1.0, 12.0
FLOOR_NM = (
    2.0  # AFM height noise and levelling, assumed; the scatter of the ground inside the same window takes over when it is larger
)


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def cut(v):
    v = np.log(np.maximum(np.asarray(v, float), 1e-3))
    return float(filters.threshold_otsu(v)) if len(v) > 5 and np.ptp(v) > 0 else float(np.median(v)) if len(v) else 0.0


def norm(p):
    s = sum(p.values())
    return {k: v / s for k, v in p.items()}


def rich(o, rel):
    """Name of a composition from its position in the range of each map (0 = poorest, 1 = richest place of the sample)."""
    high = [e for e, v in sorted(rel.items(), key=lambda t: -t[1]) if v > 0.6 and o["elements"].get(e, 0) > -1]
    return high


def priors(O, X, d):
    """Classes allowed for each object, with the reading of the fast images."""
    C = X["comp"]
    solid = bool(C and C["use"])
    X["solid"] = solid
    rel = C["rel"] if solid else {}
    n_px = X["mask"].sum()
    small = [o for o in O if o["kind"] == "small"]
    dark = [o for o in small if o["features"]["bsd"] < 0]
    tc, ts = cut([-o["features"]["bsd"] for o in dark]), cut([o["features"]["slope"] for o in dark]) if d["q"] else 0
    main = float(np.median([copper_share(o["elements"]) for o in O if o["kind"] == "grain" and o["eds_seen"]] or [0]))
    for o in O:
        f, k = o["features"], o["kind"]
        o["teacher"] = None
        ch = []
        name = "SE" if d["q"] is None else "BSD sum"
        if k == "mount":
            p = {"mount": 0.97, "sample": 0.03}
            ch = [name, "texture"]
        elif k == "line" and solid and o.get("along_scan"):
            p = {"scan artefact or scratch": 0.8, "scratch": 0.2}
            ch = [name, "shape"]
        elif k == "line":
            p = {"scratch": 0.85, "other line": 0.15} if solid else {"edge or thread": 0.7, "scratch": 0.3}
            ch = [name, "shape"]
        elif (
            k == "spot"
        ):  # Si K (1.74 keV) and Ta M (1.71 keV) are one peak for this detector: the map says "Si or Ta", whatever its label
            p = {
                ("Si or Ta signal" if o["element"] in ("Si", "Ta") else f"{o['element']} signal")
                + (" in a pore" if o.get("in_void") else ""): 0.6,
                "noise of the map": 0.4,
            }
            ch = [f"EDS {o['element']}"]
        elif k == "void":
            p = {"crack" if f["elongation"] > 3 else "pore": 0.85, "dark defect": 0.15}
            ch = ["SE"]
        elif k == "group":
            p = {"bundle": 0.9, "chance cluster": 0.1}
            ch = [name, "spacing"] + (["EDS"] if solid else [])
        elif k in ("region", "body") and solid:
            i = o.get("comp")
            r = rel.get(i, {})
            hi = [e for e, v in r.items() if v > 0.6]
            ch = ["EDS " + e for e in r] or [name]
            poor = bool(r) and max(r.values()) < 0.2
            if k == "body":
                ch = [name] + ch
            m = ndi.binary_closing(np.pad(o["mask"], 12), iterations=8)[12:-12, 12:-12]
            fill = ndi.binary_fill_holes(m)
            L, nh = ndi.label(fill & ~m)
            hole = np.bincount(L.ravel())[1:].max() if nh else 0
            yy, xx = np.nonzero(o["mask"])
            c = np.linalg.lstsq(np.c_[2 * yy, 2 * xx, np.ones(len(yy))], yy**2 + xx**2, rcond=None)[0]
            rad = np.hypot(yy - c[0], xx - c[1])
            ring = hole > 0.3 * fill.sum() or (
                rad.std() < 0.1 * rad.mean() and o["mask"].any(1).sum() > rad.mean() and o["mask"].any(0).sum() > rad.mean()
            )
            t = np.percentile(ndi.distance_transform_edt(m)[m], 95) * 2
            diam = 2 * rad.mean()
            if o.get("zone"):
                p = {"zone of packed grains": 0.95, "other region": 0.05}
            elif k == "body":
                p = {"inclusion": 0.93, "hole": 0.07} if poor else {"inclusion": 0.6, "hole": 0.4}
            elif poor:
                p = {"inclusion": 0.8, "other region": 0.2}
            elif hi:
                main = max(hi, key=r.get)
                base = f"{main}-rich"
                what = base + (
                    " barrier ring"
                    if ring and t < 0.08 * diam
                    else " jacket" if ring and X["spacing"]["packed"] else " matrix" if X["spacing"]["packed"] else " alloy"
                )
                second = sorted(r.values())[-2] if len(r) > 1 else 0
                q = 0.5 + 0.48 * sig(6 * (r[main] - second) - 1)
                p = {what: q, "other region": 1 - q}
            else:
                p = {"mixed region": 0.6, "other region": 0.4}
        elif k == "grain":
            p = {"filament": 0.45, "bundle": 0.15, "matrix piece": 0.2, "dark defect": 0.2}
            ch = [name, "shape"]
            if solid and not o["eds_seen"]:
                p = {"not named: no EDS here": 1.0}
                o["blank"] = True
            elif f["bsd"] < -2.5 and f["se"] < -2.5:
                p = {"dark defect": 0.85, "matrix piece": 0.1, "filament": 0.05}
            elif solid and o["eds_seen"]:
                o["teacher"], w, ch2 = grain_by_eds(o, main)
                ch += ch2
                p = {c: (w if c == o["teacher"] else (1 - w) / 3) for c in p}
        elif solid:  # small spots on metal
            s = min(1.0, abs(f["bsd"]) / 8)
            ch = [name, "size"]
            p = (
                {"dark defect": 0.5 + 0.45 * s, "noise": 0.5 - 0.45 * s}
                if f["bsd"] < 0
                else {"bright speck": 0.4 + 0.4 * s, "noise": 0.6 - 0.4 * s}
            )
        else:
            ch = [name] + (["BSD slopes"] if d["q"] else [])
            big = o["area_um2"] > 0.004 * n_px * d["px"][0] * d["px"][1]
            if f["bsd"] < 0:
                if big:
                    p = {"thick area": 0.6, "hill": 0.2, "island": 0.2}
                else:
                    b = 0.5 * sig(4 * (np.log(-f["bsd"] + 1e-3) - tc)) + 0.5 * sig(4 * (np.log(f["slope"] + 1e-3) - ts))
                    b = 0.1 + 0.75 * b
                    p = {"bit": b * 0.95, "island": (1 - b) * 0.95, "hill": 0.03, "no relief": 0.02}
            elif big:
                p = {"low area": 0.65, "hill": 0.2, "no relief": 0.15}
            else:
                p = {"hole": 0.8, "hill": 0.08, "bit": 0.05, "no relief": 0.07}
        o["prior"] = norm(p)
        o["channels"] = ch
        o["measured"] = None
    vectors(O)


def copper_share(e):
    cu = e.get("Cu", 0)
    return cu / (cu + sum(x for k, x in e.items() if k in ("Nb", "Sn", "Ta", "Ti")) + 1e-9)


def grain_by_eds(o, main):
    """Copper against the metal of the filaments. A field whose typical grain is a mixture shows bundles with unresolved filaments; in a field of pure
    grains a mixture is only the blur of the map at the border of a small grain."""
    c = copper_share(o["elements"])
    mixed = main > 0.35
    hi = 0.5 * (main + 1)
    if c > hi:
        return "matrix piece", 0.5 + 0.48 * sig(15 * (c - hi)), ["EDS Cu", "EDS Nb"]
    if mixed:
        return "bundle", 0.5 + 0.48 * sig(15 * (hi - c)), ["EDS Cu", "EDS Nb", "EDS Sn"]
    return "filament", 0.5 + 0.48 * sig(12 * (hi - c) - 1), ["EDS Nb", "EDS Cu"]


def vectors(O):
    """Numbers on a common scale: robust spread of this field. Logarithm of the sizes of the contrasts, with their sign."""
    if not O:
        return
    A = np.array(
        [
            [
                (
                    np.sign(o["features"][n]) * np.log1p(abs(o["features"][n]))
                    if n in ("bsd", "se", "slope", "edge", "height")
                    else o["features"][n]
                )
                for n in NAMES
            ]
            for o in O
        ]
    )
    A[:, NAMES.index("elongation")] = np.log(np.maximum(A[:, NAMES.index("elongation")], 1))
    kinds = np.array([o["kind"] for o in O])
    for k in set(kinds):
        i = kinds == k
        B = A[i]
        s = 1.4826 * np.median(np.abs(B - np.median(B, 0)), 0)
        s = np.where(s > 1e-6, s, np.maximum(B.std(0), 1e-6))
        A[i] = np.clip((B - np.median(B, 0)) / s, -4, 4)
    for o, a in zip(O, A):
        o["vector"] = a


def alike(O, width=1.0):
    """Similarity 0..1 between objects of the same kind."""
    V = np.array([o["vector"] for o in O])
    k = np.array([o["kind"] for o in O])
    D = ((V[:, None] - V[None]) ** 2).mean(-1)
    S = np.exp(-D / (2 * width**2))
    S[k[:, None] != k[None]] = 0
    b = np.array([o["features"]["bsd"] > 0 for o in O])
    S[b[:, None] != b[None]] = 0
    return S  # a bright object says nothing about a dark one


CAP = 0.97  # nothing here is checked well enough to say more


def own_exponent(readings):
    """Was the stated certainty too low or too high? One exponent on the votes, learnt only from the windows this plan has paid for: (stated, right or not).
    Pulled towards 1 (no change) as if by five neutral readings."""
    if len(readings) < 4:
        return 1.0
    q = np.clip([r[0] for r in readings], 0.02, 0.98)
    ok = np.array([r[1] for r in readings], float)
    best = (1e9, 1.0)
    for g in np.arange(0.5, 2.55, 0.1):
        z = q**g / (q**g + (1 - q) ** g)
        best = min(best, (float(-(ok * np.log(z) + (1 - ok) * np.log(1 - z)).sum() + 5 * np.log(g) ** 2), float(g)))
    return round(best[1], 2)


def own_cut(steep):
    """Island or bit. A domain that formed while the film was wet settles to a shallow cap; a piece torn out stands with steep sides. Physics gives the order,
    not the number: the cut in height over width is taken from the raised objects this plan has measured, once they fall into two clear groups. Else None.
    """
    v = np.sort(np.log(np.maximum(steep, 1e-4)))
    best = (0.0, None)
    if len(v) < 6:
        return None
    for k in range(2, len(v) - 1):
        a, b = v[:k], v[k:]
        sd = np.sqrt((a.var() * len(a) + b.var() * len(b)) / len(v)) + 0.1
        best = max(best, (float((b.mean() - a.mean()) / sd), float((a[-1] + b[0]) / 2)), key=lambda t: t[0])
    return float(np.exp(best[1])) if best[0] > 2.5 else None


def raised_name(steep, cut, prior):
    """(name, certainty that it is this one of the two, decided). Without a cut the AFM says only 'raised', and the fast images keep their say between the two."""
    if cut is None:
        w = prior.get("bit", 0.01) / (prior.get("bit", 0.01) + prior.get("island", 0.01))
        return ("bit", w, False) if w > 0.5 else ("island", 1 - w, False)
    return "bit" if steep > cut else "island", sig(4 * abs(np.log(max(steep, 1e-4) / cut))), True


def update(O, S, temper=1.0):
    """Votes of all direct answers; own measurement counts most."""
    T = [i for i, o in enumerate(O) if o["measured"] and o["measured"]["cls"]]
    for i, o in enumerate(O):
        if o.get("blank"):
            o.update(p=dict(o["prior"]), cls=next(iter(o["prior"])), sure=0.0, votes=0.0)
            continue
        v = {c: VOTES_PRIOR * q for c, q in o["prior"].items()}
        for j in T:
            m = O[j]["measured"]
            w = VOTES_OWN if i == j else S[i, j] if S[i, j] > 0.05 else 0
            if w and (i == j or O[i]["kind"] == O[j]["kind"]):
                for c, q in m["p"].items():
                    if q > 0:
                        v[c] = v.get(c, 0) + w * q
        s = sum(v.values())
        p = {c: x / s for c, x in v.items()}
        o["plain_sure"] = float(max(p.values()))
        if temper != 1.0:
            p = norm({c: x**temper for c, x in p.items()})
        o["p"] = p
        o["cls"] = max(p, key=p.get)
        o["sure"] = min(CAP, float(p[o["cls"]]))
        o["votes"] = float(s - VOTES_PRIOR)


def read_window(o, m, solid, px, busy=None, cut=None):
    """Direct answer from a slow window: height of the object over the ground around it, and how soft it is. None when too little of it was covered."""
    M = o["mask"][m["rows"], m["cols"]]
    ok = m["covered"]
    big = M.mean() > 0.6
    if (M & ok).sum() < 0.6 * min(M.sum(), o["mask"].sum()) or (M & ok).sum() < 6:
        return None
    b = None if busy is None else busy[m["rows"], m["cols"]] & ~M
    g = rings(M, np.zeros_like(M) if b is None else b, 2, 10) & ok
    h = m["height_nm"]
    if g.sum() < 20:
        return None
    dh = float(np.median(h[M & ok]) - np.median(h[g]))
    sd = 1.4826 * float(np.median(np.abs(h[g] - np.median(h[g]))))
    t = max(FLOOR_NM, sd)
    z = abs(dh) / t
    soft = None
    if "stiffness" in m:
        s = m["stiffness"]
        a, c = np.median(s[M & ok]), np.median(s[g])
        e = 1.4826 * np.median(np.abs(s[g] - c)) + 1e-12
        soft = float((a - c) / e)
    out = dict(
        height_nm=round(dh, 1),
        ground_sd_nm=round(sd, 1),
        softness_z=None if soft is None else round(soft, 1),
        relief="raised" if dh > t else "sunk" if dh < -t else "flat",
        channels=["AFM height"] + (["AFM stiffness"] if soft is not None else []),
    )
    if solid:  # on metal the AFM gives the relief; the class comes from composition. A dark spot that is also a step is no noise
        if o["kind"] == "void":  # here the AFM can say no: a pore or a crack must be lower than the metal around it
            q = 0.95 if out["relief"] == "sunk" else 0.5
            me = o.get("cls", "pore")
            me = "pore" if me == "dark defect" else me
            out.update(
                cls=me if q > 0.5 else "dark defect",
                p={me: q, "dark defect": 1 - q} if q > 0.5 else {"dark defect": 0.6, me: 0.4},
            )
            return out
        real = o["kind"] == "small" and out["relief"] != "flat" and o.get("cls", "noise") != "noise"
        out.update(cls=o["cls"] if real else None, p={o["cls"]: 0.95, "noise": 0.05} if real else {})
        return out
    sure = 0.5 + 0.48 * sig(3 * (z - 1.3))
    steep = dh / (1000 * max(o["size_um"], 0.05))
    area = o["kind"] == "body" or o["prior"].get("low area") or o["prior"].get("thick area")
    if dh < -t:
        c = "low area" if area else "hole"
    elif dh > t:
        if area:
            c = "thick area"
        else:
            c, w, sharp = raised_name(steep, cut, o["prior"])
            out.update(steep=steep, decided=sharp, raised_sure=sure)
            if c == "island" and soft is not None and soft > -1:
                c = "hill"  # shallow and not softer than the film: the film goes over something
            else:
                out["open"] = "soft or stiff" if c == "island" and soft is None else None
                two = {"island", "bit"} - {c}
                out.update(cls=c, p={c: sure * w, two.pop(): sure * (1 - w), "no relief": 1 - sure})
                return out
    else:
        c = "no relief"
        sure = 0.5 + 0.4 * (1 - z)
    others = [k for k in o["prior"] if k != c] or ["no relief"]
    out.update(cls=c, p={c: sure, **{k: (1 - sure) / len(others) for k in others}})
    return out


def only_afm(m, known, px):
    """Objects that stand out in the slow window and were not in the list: the fast images did not show them."""
    h, ok = m["height_nm"], m["covered"]
    a = np.where(ok, h, np.nanmedian(h))
    a = a - ndi.median_filter(a, size=min(41, max(5, min(a.shape) // 2 * 2 - 1)))
    a = ndi.gaussian_filter(a, 1)
    sd = 1.4826 * np.median(np.abs(a[ok] - np.median(a[ok])))
    t = max(2 * FLOOR_NM, 4 * sd)
    out = []
    for sg in (1, -1):
        L, n = ndi.label((sg * a > t) & ok)
        for i in range(1, n + 1):
            q = L == i
            if (
                q.sum() * px[0] * px[1] < 0.03
                or q[0].any()
                or q[-1].any()
                or q[:, 0].any()
                or q[:, -1].any()
                or known[m["rows"], m["cols"]][q].mean() > 0.2
            ):
                continue
            out.append((q, sg))
    return out
