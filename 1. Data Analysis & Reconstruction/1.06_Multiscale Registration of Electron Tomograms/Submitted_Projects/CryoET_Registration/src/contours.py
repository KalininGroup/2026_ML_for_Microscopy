"""Binary contours, coarse-to-fine scale search and checks at the selected depth."""

import math
from functools import lru_cache
from itertools import product

import numpy as np
import tilts as tilt
from scipy import fft
from scipy import ndimage as ndi

from float_search import prior, raw, write_json

CENTER = np.array([33.5, 275.5, 275.5, 1.0])
SCALES = np.round(np.arange(5, 21) / 10, 1)
B = 0.275


def theta(t):
    return prior[t]["angle_cw_deg"]


def rot(a):
    s, c = np.sin(np.deg2rad(a)), np.cos(np.deg2rad(a))
    return np.array([[c, s], [-s, c]])


def transform(t, f, z, y, x):
    T = np.eye(4)
    T[0, 0] = B
    T[1:3, 1:3] = B * f * rot(theta(t))
    T[:3, 3] = np.array([z, y, x]) - T[:3, :3] @ [33.5, 275.5, 275.5]
    return T


ZDS = (-4, -2, 0, 2, 4)
RAD = 222
XY = 16
# Validation rules fixed before running, in the same units for main and off-target ROIs.
RULES = {
    "core_floor": 0.14,
    "side_floor": 0.05,
    "sides_needed": 3,
    "depth_floor": 0.06,
    "depth_fraction": 0.5,
    "depth_min": 2,
    "shift_percentile": 95,
    "tilt_train_min_mean": 0.05,
    "tilt_train_min_above_point1": 4,
    "tilt_train_min_angle_ncc": 0.1,
}


def mask(im, ratio=1.0):
    im = np.clip(im, -1.25, 0.34375)
    band = ndi.gaussian_filter(im, 1.12 / ratio) - ndi.gaussian_filter(im, 6.0 / ratio)
    med = np.median(band[::3, ::3])
    scale = max(1.0e-7, 1.4826 * np.median(np.abs(band[::3, ::3] - med)))
    fg = band < med - 1.0 * scale
    labels, _ = ndi.label(fg, structure=np.ones((3, 3)))
    keep = np.bincount(labels.ravel()) >= int(np.ceil(4 / ratio**2))
    keep[0] = False
    return keep[labels]


def scaled(t, m, f, half=None):
    if half is None:
        half = int(np.ceil(284 * B * f))
    r = rot(-theta(t)) / (B * f)
    return (
        ndi.affine_transform(
            m.astype("f"),
            r,
            275.5 - r @ [half, half],
            (2 * half + 1,) * 2,
            order=1,
            mode="constant",
        )
        >= 0.5
    )


def cut(t, h, f):
    half = int(np.floor(158 * B * f))
    return scaled(t, h, f, half)


def iou_k(a, b, n, inter):
    e = a * b / n
    k = (2 * inter - 2 * e) / np.maximum(a + b - 2 * e, 1.0e-9)
    dice = 2 * inter / np.maximum(a + b, 1.0)
    return k, dice


def pair(a, b):
    return iou_k(float(a.sum()), float(b.sum()), a.size, float((a & b).sum()))


def scan(mid, tpl):
    # Cross-correlate all center shifts in [-16,16]^2, independently per z.
    w = len(tpl)
    l = w // 2 + XY
    region = mid[:, RAD - l : RAD + l + 1, RAD - l : RAD + l + 1]
    a = region.astype("f")
    ny = fft.next_fast_len(a.shape[1])
    k = fft.rfft2(tpl.astype("f"), s=(ny, ny)).conj()
    score = fft.irfft2(fft.rfft2(a, s=(ny, ny)) * k, s=(ny, ny))[:, : 2 * XY + 1, : 2 * XY + 1]
    cc = np.rint(score).astype("f8")
    assert abs(score - cc).max() < 0.25
    integ = np.pad(a.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
    cnt = (integ[:, w:, w:] - integ[:, :-w, w:] - integ[:, w:, :-w] + integ[:, :-w, :-w]).astype(
        "f8"
    )
    p = float(tpl.sum())
    N = tpl.size
    kval, dice = iou_k(p, cnt, N, cc)
    kval[(cnt < 0.01 * N) | (cnt > 0.75 * N)] = -1
    if p < 0.01 * N or p > 0.75 * N:
        kval[:] = -1
    dy, dx = np.unravel_index(kval.reshape(150, -1).argmax(1), kval.shape[1:])
    z = np.arange(150)
    for i in (0, 4, 12, 78, 149):
        assert (
            abs(
                dice[i, dy[i], dx[i]]
                - pair(tpl, region[i, dy[i] : dy[i] + w, dx[i] : dx[i] + w])[1]
            )
            < 1.0e-8
        )
    return kval, dy - XY, dx - XY, dice[z, dy, dx], kval[z, dy, dx]


DIRECTIONS = ("top", "right", "bottom", "left")


def controls():
    # 32 displaced patches from the same section, all outside the translation search radius.
    return [(0, 0)] + [
        (int(round(d * np.sin(a))), int(round(d * np.cos(a))))
        for d in (24, 40)
        for a in np.arange(16) * np.pi / 8
    ]


SH = controls()


def region_mask(f):
    half = int(np.floor(254 * B * f))
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    maxv = np.maximum(abs(yy), abs(xx))
    loc = np.argmax(np.stack([-yy, xx, yy, -xx]), axis=0)
    return half, [((loc == i) & (maxv >= np.ceil(174 * B * f))) for i in range(4)]


def stat(k, minimum):
    q = float(np.percentile(k[1:], RULES["shift_percentile"]))
    return {
        "value": float(k[0]),
        "q95": q,
        "threshold": max(minimum, q),
        "passed": bool(k[0] > max(minimum, q)),
    }


def seed(t):
    return tuple(int(round(v)) for v in prior[t]["seed_yx"])


def xyz(T):
    return (np.asarray(T) @ CENTER)[2::-1]


def ratio(T):
    return float(np.linalg.norm(T[:3, 1]))


def planar_ok(T):
    q = np.asarray(T) @ np.array([[33.5, y, x, 1] for x in (0, 551) for y in (0, 551)]).T
    return bool(q[1:3].min() >= 0 and q[1:3].max() <= 1121)


def zscore(T):
    return T[0, 0] * np.arange(18, 50) + T[0, 3]


def supported(T):
    z = zscore(T)
    return planar_ok(T) and all(np.any((v >= 0) & (v <= 149)) for v in np.split(z, [11, 21]))


def check(t, T):
    assert np.array_equal(T[3], [0, 0, 0, 1]) and np.all(T[[0, 0, 1, 2], [1, 2, 0, 0]] == 0)
    np.testing.assert_allclose(T[0, 0], B)
    np.testing.assert_allclose(T[1:3, 1:3].T @ T[1:3, 1:3], np.eye(2) * ratio(T) ** 2, atol=1e-12)
    assert supported(T) and np.linalg.det(T) > 0, (t, T)


def medium_mask(cy, cx):
    """Segment each real crop before zero padding to preserve edge statistics."""
    y0 = max(cy - RAD, 0)
    y1 = min(1122, cy + RAD + 1)
    x0 = max(cx - RAD, 0)
    x1 = min(1122, cx + RAD + 1)
    region = raw("014")[:, y0:y1, x0:x1]
    sy = y0 - cy + RAD
    sx = x0 - cx + RAD
    full = np.zeros((150, 2 * RAD + 1, 2 * RAD + 1), bool)
    for z, v in enumerate(region):
        full[z, sy : sy + len(v), sx : sx + v.shape[1]] = mask(v)
    return full


def high_masks(t):
    h = raw(t)
    mm = []
    for d in ZDS:
        ix = 33.5 + d / B + np.arange(6) - 2.5
        a = np.floor(ix).astype(int)
        r = (ix - a).astype("f")[:, None, None]
        v = ((1 - r) * h[a] + r * h[a + 1]).mean(0)
        mm.append(mask(v, B))
    return np.array(mm)


def rank(t, cy, cx, full, mh, factors):
    """Keep one fully covered centre per scale and section, ranked by kappa."""
    table = []
    dy, dx = np.mgrid[-XY : XY + 1, -XY : XY + 1]
    for f in factors:
        tpl = cut(t, mh[2], f)
        score, _, _, _, _ = scan(full, tpl)
        # Retain only fully supported central templates. Full field checked again in validation.
        half = len(tpl) // 2
        good = (
            (cy + dy >= half)
            & (cx + dx >= half)
            & (cy + dy <= 1121 - half)
            & (cx + dx <= 1121 - half)
        )
        score[:, ~good] = -1.0
        sy, sx = np.unravel_index(score.reshape(150, -1).argmax(1), good.shape)
        for z in range(150):
            iy = int(sy[z] - XY)
            ix = int(sx[z] - XY)
            k = float(score[z, sy[z], sx[z]])
            if k <= -1:
                continue
            roi = full[
                z, RAD + iy - half : RAD + iy + half + 1, RAD + ix - half : RAD + ix + half + 1
            ]
            corr, dice = pair(tpl, roi)
            assert abs(k - corr) < 1e-9
            table.append(
                {
                    "f": float(f),
                    "z": z,
                    "y": int(cy + iy),
                    "x": int(cx + ix),
                    "side": len(tpl),
                    "kappa": k,
                    "dice": float(dice),
                }
            )
    table.sort(key=lambda v: -v["kappa"])
    return table


def review(t, ctx, ranked, sy, sx, m, h, delta=None):
    """Freeze each pose while checking side sectors, adjacent slabs and even-index tilts."""

    @lru_cache(maxsize=20)
    def templates(f):
        half, sel = region_mask(f)
        if delta is not None:
            iy, ix = np.mgrid[-half : half + 1, -half : half + 1]
            dy, dx = np.rint(B * f * rot(theta(t)) @ delta).astype(int)
            keep = (abs(iy - dy) > np.ceil(99 * B * f)) | (abs(ix - dx) > np.ceil(99 * B * f))
            sel = [s & keep for s in sel]
        return half, sel, [scaled(t, v, f, half) for v in h]

    def evaluate(i):
        u = dict(rank=i + 1, **ranked[i])
        f = u["f"]
        z = u["z"]
        y = u["y"]
        x = u["x"]
        T = transform(t, f, z, y, x)
        u["T_zyx"] = T.tolist()
        u["accepted"] = False
        if not supported(T):
            u["reason"] = "coverage"
            return u
        half, sel, high = templates(f)
        shifts = [
            (dy, dx)
            for dy, dx in SH
            if half <= y + dy <= 1121 - half and half <= x + dx <= 1121 - half
        ]
        assert shifts[0] == (0, 0) and len(shifts) >= 10
        u["n_controls"] = len(shifts) - 1

        def one(d):
            areas = []
            for dy, dx in shifts:
                yy = y - sy + RAD + dy
                xx = x - sx + RAD + dx
                b = m[z + d, yy - half : yy + half + 1, xx - half : xx + half + 1]
                assert b.shape == high[0].shape
                areas.append(b)
            h0 = high[ZDS.index(d)]
            if d:
                return stat([pair(h0, b)[0] for b in areas], RULES["depth_floor"])
            return {
                name: stat([pair(h0[mask], b[mask])[0] for b in areas], RULES["side_floor"])
                for name, mask in zip(DIRECTIONS, sel)
            }

        sides = one(0)
        depths = {str(d): one(d) for d in ZDS if d and 0 <= z + d < 150}
        count = lambda q: sum(v["passed"] for v in q.values())
        nside = count(sides)
        nd = count(depths)
        u.update(
            sides=sides,
            depths=depths,
            n_side=nside,
            n_depth=nd,
            side_pass=nside >= RULES["sides_needed"],
            depth_pass=nd
            >= max(math.ceil(len(depths) * RULES["depth_fraction"]), RULES["depth_min"]),
            center_pass=u["kappa"] >= RULES["core_floor"],
            angle_pass=False,
        )
        if u["side_pass"] and u["depth_pass"]:
            angles(u)
        u["reason"] = ",".join(
            k
            for k in ["center", "side", "depth", "angle"]
            if not u[k + "_pass"] and (k != "angle" or "tilt" in u)
        )
        u["accepted"] = all(u[k + "_pass"] for k in ["center", "side", "depth", "angle"])
        return u

    def angles(u):
        if "tilt" in u:
            return
        try:
            q = tilt.evaluate(ctx, np.array(u["T_zyx"]))
        except ValueError as exc:
            if "outside image" not in str(exc):
                raise
            u["tilt"] = {"error": str(exc)}
            return
        a = np.array(q["ncc"])
        q.update(
            even_mean=float(a[::2].mean()),
            odd_mean=float(a[1::2].mean()),
            even_above=int((a[::2] >= RULES["tilt_train_min_angle_ncc"]).sum()),
        )
        u["tilt"] = q
        u["angle_pass"] = bool(
            q["even_mean"] >= RULES["tilt_train_min_mean"]
            and q["even_above"] >= RULES["tilt_train_min_above_point1"]
        )

    trace = []
    p = None
    for i, r in enumerate(ranked):
        if r["kappa"] < RULES["core_floor"]:
            break
        u = evaluate(i)
        trace.append(u)
        if u["accepted"]:
            p = u
            break

    return {"seed_yx": [sy, sx], "tried": len(trace), "winner": p, "attempts": trace}


def patch_retry(t, ctx, cy, cx, m, mh):
    """Retest alternate anchor patches for the two weak fields."""
    # Predefined noncentral targets from high-magnification structure inspection alone.
    # Offsets in y,x, native voxels; do not change the scoring/validation thresholds.
    offsets = {
        "006": [(0, 140), (-140, 0), (140, 0)],
        "008": [(-140, -140), (-140, 0), (0, -140)],
    }.get(t, [])
    results = []
    for delta in offsets:
        table = []
        for f in SCALES:
            dy, dx = np.rint(B * f * rot(theta(t)) @ delta).astype(int)
            iy, ix = np.mgrid[-XY : XY + 1, -XY : XY + 1]
            half = int(np.floor(90 * B * f))
            h = scaled(t, mh[2], f, half + max(abs(dy), abs(dx)))
            center = len(h) // 2
            tpl = h[
                center + dy - half : center + dy + half + 1,
                center + dx - half : center + dx + half + 1,
            ]
            n = half + XY
            patch = m[:, RAD + dy - n : RAD + dy + n + 1, RAD + dx - n : RAD + dx + n + 1]
            # A correlation computed on a cropped region, with the same valid-placement formula as scan.
            assert patch.shape[1:] == (2 * n + 1, 2 * n + 1)
            width = len(tpl)
            sz = fft.next_fast_len(len(patch[0]))
            w = patch.astype("f")
            cc = np.rint(
                fft.irfft2(
                    fft.rfft2(w, s=(sz, sz)) * fft.rfft2(tpl.astype("f"), s=(sz, sz)).conj(),
                    s=(sz, sz),
                )[:, :33, :33]
            ).astype("f8")
            it = np.pad(w.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
            b = (
                it[:, width:, width:]
                - it[:, :-width, width:]
                - it[:, width:, :-width]
                + it[:, :-width, :-width]
            ).astype("f8")
            good = (
                (cy + dy + iy >= half)
                & (cx + dx + ix >= half)
                & (cy + dy + iy <= 1121 - half)
                & (cx + dx + ix <= 1121 - half)
            )
            k, dc = iou_k(float(tpl.sum()), b, tpl.size, cc)
            k[:, ~good] = -1
            k[(b < 0.01 * tpl.size) | (b > 0.75 * tpl.size)] = -1
            if not 0.01 <= tpl.mean() <= 0.75:
                continue
            ys, xs = np.unravel_index(k.reshape(150, -1).argmax(1), good.shape)
            for z, (yy, xx) in enumerate(zip(ys, xs)):
                val = k[z, yy, xx]
                if val <= -1:
                    continue
                assert abs(val - pair(tpl, patch[z, yy : yy + width, xx : xx + width])[0]) < 1.0e-8
                table.append(
                    {
                        "f": float(f),
                        "z": z,
                        "y": int(cy + yy - XY),
                        "x": int(cx + xx - XY),
                        "side": width,
                        "kappa": float(val),
                        "dice": float(dc[z, yy, xx]),
                    }
                )
        table.sort(key=lambda v: -v["kappa"])
        d = review(t, ctx, table, cy, cx, m, mh, delta)
        d.update(delta_yx=delta, n=len(table), top=table[0] if table else None)
        results.append(d)
        print(t, delta, "tried", d["tried"], "winner", bool(d["winner"]), flush=True)
    return results


def alternatives(t, ctx, y, x, m, h):
    """Try eight neighboring regions, the original 3D peak and alternate anchors."""
    options = [(y + dy, x + dx) for dy, dx in product((-33, 0, 33), repeat=2) if dy or dx]
    options.append(tuple(int(round(v)) for v in prior[t]["coarse_center_zyx"][1:]))
    regions = []
    for cy, cx in options:
        area = medium_mask(cy, cx)
        table = rank(t, cy, cx, area, h, SCALES)
        result = review(t, ctx, table, cy, cx, area, h)
        regions.append(result)
        print("Retry", t, cy, cx, result["tried"], bool(result["winner"]), flush=True)
    patches = patch_retry(t, ctx, y, x, m, h)
    return {"regions": regions, "areas": patches}


def fine_scales(first):
    """Bracket with the two best distinct scale factors, including both endpoints."""
    a = first[0]
    b = next(x for x in first if x["f"] != a["f"])
    lo, hi = sorted(int(round(v["f"] * 100)) for v in (a, b))
    return [i / 100.0 for i in range(lo, hi + 1)]


def locate(t, output):
    """Reproduce the two contour rounds. Never subdivide a rejected coarse interval."""
    cy, cx = seed(t)
    h = high_masks(t)
    m = medium_mask(cy, cx)
    ctx = tilt.prepare(t)
    first = rank(t, cy, cx, m, h, SCALES)
    result = review(t, ctx, first, cy, cx, m, h)
    write_json(output / (t + "_coarse.json"), dict(**result, candidates=first))
    if not result["winner"]:
        retries = alternatives(t, ctx, cy, cx, m, h)
        write_json(output / (t + "_alternatives.json"), retries)
        if any(r["winner"] for r in retries["regions"] + retries["areas"]):
            raise RuntimeError(
                f"Unexpected alternative pass for {t}. Inspect the new candidates before accepting a pose."
            )
        return None
    factors = fine_scales(first)
    second = rank(t, cy, cx, m, h, factors)
    for f in (factors[0], factors[-1]):
        assert [v for v in second if v["f"] == f] == [v for v in first if v["f"] == f]
    result = review(t, ctx, second, cy, cx, m, h)
    write_json(output / (t + "_fine.json"), dict(**result, factors=factors, candidates=second))
    if not result["winner"]:
        return None
    return np.array(result["winner"]["T_zyx"])
