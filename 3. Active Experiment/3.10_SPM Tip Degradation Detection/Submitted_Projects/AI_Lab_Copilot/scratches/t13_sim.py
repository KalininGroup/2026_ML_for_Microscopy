"""Track T, t13: tips as free height maps and the scan windows they give. No torch here (the workers stay small).

    conda run -n microhack --no-capture-output python scratches/t13_sim.py            # self-check and speed

`free_tip(rng, px)`: a kernel (2 HY + 1, 2 HX + 1) <= 0 nm, highest pixel at the centre (= 0), any shape: a cone with a round cap whose
radius and half-angle change with the direction, tilted, cut by an inclined or off-centre facet, with a chipped corner, with shoulders
beside the apex, with a smooth random unevenness; several of these at once, every direction equally likely. No symmetric part is
assumed anywhere. `pyramid_tip`: tips bounded by 3 to 5 plane faces; NEVER used in training, a test family.
`windows(job)`: one surface, several windows, each with its own tip. The contact image is the grey dilation of the surface with the tip
map (the maximum rule, same orientation as the organisers' `dilate_rows`, checked), rows before the onset with the earlier tip. Then
either the organisers' trace / retrace (descent limit, tilt, bow, pixel noise) or the feedback loop of the demo (`copilot.sim.afm_sim`).
"""
import math
import sys
import time
from pathlib import Path

import numba
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot import contracts as c                                   # noqa: E402
from copilot.learned.data import CONTEXT, KERNEL_HALF, WIDTH, prepare  # noqa: E402
from copilot.official import datasets                                # noqa: E402
from copilot.official.sparse import SPARSE_KINDS, sparse_surface     # noqa: E402

HY, HX = KERNEL_HALF
MARGIN = 14                                                          # px around the kernel while a tip is drawn
MAX_DEPTH = 30.0                                                     # nm; deeper parts of a tip are never asked for
FAMILIES = ("nominal", "round", "organisers", "free", "pyramid", "fixed")
SCENES = ("organisers", "sparse", "spikes")
MIX = (0.10, 0.12, 0.18, 0.60)                                       # training shares of the first four families
DAY_MIX = {"mix": (0.20, 0.20, 0.15, 0.45), "scenes": (0.30, 0.25, 0.45), "min_relief": 1.0}   # t13b: more unchanged / round tips, flat scenes


# ---------------------------------------------------------------- tips
def _grid(px, rng):
    """u, v (nm) of the drawing grid; the apex lies at a random place within its pixel."""
    ou, ov = rng.uniform(-0.5, 0.5, 2)
    u = (np.arange(-HX - MARGIN, HX + MARGIN + 1) + ou) * px
    v = ((np.arange(-HY - MARGIN, HY + MARGIN + 1) + ov) * px)[:, None]
    return u, v


def centred(t):
    """Crop so that the highest pixel is the centre and 0 nm. Nearly equal heights: the one nearest to the middle of the flat top."""
    t = t - t.max()
    inner = t[MARGIN:-MARGIN, MARGIN:-MARGIN]
    y, x = np.nonzero(inner >= inner.max() - 0.02)
    k = np.argmin((y - y.mean()) ** 2 + (x - x.mean()) ** 2)
    y, x = int(y[k]), int(x[k])                                      # in the cropped frame; the kernel is moved to it
    out = np.full((2 * HY + 1, 2 * HX + 1), -1000.0)
    full_y, full_x = y + MARGIN, x + MARGIN
    r0, r1 = full_y - HY, full_y + HY + 1
    q0, q1 = full_x - HX, full_x + HX + 1
    a0, a1 = max(r0, 0), min(r1, t.shape[0])
    b0, b1 = max(q0, 0), min(q1, t.shape[1])
    out[a0 - r0:a1 - r0, b0 - q0:b1 - q0] = t[a0:a1, b0:b1]
    out = np.minimum(out - out[HY, HX], 0.0)
    return np.maximum(out, -200.0).astype(np.float32)


def _depth(r, radius, angle_deg):
    a = np.radians(angle_deg)
    tangent = radius * np.cos(a)
    cap = radius - np.sqrt(np.maximum(radius ** 2 - np.minimum(r, tangent) ** 2, 0))
    return cap + np.maximum(r - tangent, 0) / np.tan(a)


def _around(theta, rng, size):
    """Smooth random function of the direction: first to third harmonic."""
    f = 0.0
    for k, w in ((1, 1.0), (2, 0.7), (3, 0.35)):
        f = f + w * size * rng.normal() * np.cos(k * (theta - rng.uniform(0, 2 * np.pi)))
    return f


def free_tip(rng, px):
    u, v = _grid(px, rng)
    r, th = np.hypot(u, v), np.arctan2(v, u)
    big = 1.6 if px > 2 else 1.0
    base = math.exp(rng.uniform(math.log(2.0), math.log(40.0))) * big
    side = rng.choice([0.0, 0.3, 0.7], p=[0.25, 0.35, 0.40])
    radius = np.clip(base * np.exp(_around(th, rng, side)), 1.5, 90.0)
    angle = np.clip(rng.uniform(12, 28) * np.exp(_around(th, rng, side * 0.5)), 8.0, 50.0)
    t = -_depth(r, radius, angle)
    if rng.random() < 0.35:                                          # shoulders beside the apex, up to 4 nm lower
        for _ in range(int(rng.integers(1, 4))):
            d, a, w = rng.uniform(3, 24) * big, rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi)
            x, y = u - d * np.cos(a), v - d * np.sin(a)
            ra, rb = np.exp(rng.uniform(math.log(4), math.log(45), 2)) * big
            p, q = x * np.cos(w) + y * np.sin(w), y * np.cos(w) - x * np.sin(w)
            t = np.maximum(t, -rng.uniform(0, 4) - p * p / (2 * ra) - q * q / (2 * rb))
    if rng.random() < 0.40:                                          # a worn facet: plane cut, inclined and off-centre
        a, slope = rng.uniform(0, 2 * np.pi), rng.choice([0.0, 1.0], p=[0.2, 0.8]) * rng.uniform(0.02, 0.6)
        n = u * np.cos(a) + v * np.sin(a)
        t = np.minimum(t, -rng.uniform(1, 25) + slope * n)
    if rng.random() < 0.30:                                          # a chipped corner: one side falls off steeply
        a = rng.uniform(0, 2 * np.pi)
        n = u * np.cos(a) + v * np.sin(a)
        t = np.minimum(t, -rng.uniform(0.8, 6) * np.maximum(n - rng.uniform(0, 10) * big, 0) - rng.uniform(0, 1.5))
    if rng.random() < 0.35:                                          # the whole tip leans
        a = rng.uniform(0, 2 * np.pi)
        t = t + rng.uniform(0.05, 0.45) * (u * np.cos(a) + v * np.sin(a))
    if rng.random() < 0.40:                                          # smooth unevenness
        from scipy.ndimage import gaussian_filter
        s = rng.uniform(3, 9) * big / px
        rough = gaussian_filter(rng.standard_normal(t.shape), s, mode="nearest")
        t = t + rough / rough.std() * rng.uniform(0.1, 1.2)
    return centred(t)


def pyramid_tip(rng, px):
    """3 to 5 plane faces with their own slopes and distances: a family the training never sees."""
    u, v = _grid(px, rng)
    big = 1.6 if px > 2 else 1.0
    n, a0 = int(rng.integers(3, 6)), rng.uniform(0, 2 * np.pi)
    t = np.zeros(np.broadcast(u, v).shape)
    for k in range(n):
        a = a0 + 2 * np.pi * (k + rng.uniform(-0.25, 0.25)) / n
        slope = 1 / np.tan(np.radians(rng.uniform(15, 65)))
        t = np.minimum(t, -slope * (u * np.cos(a) + v * np.sin(a) - rng.uniform(0, 12) * big))
    a = rng.uniform(0, 2 * np.pi)
    return centred(t + rng.uniform(0, 0.15) * (u * np.cos(a) + v * np.sin(a)))


def from_params(tip, px):
    k = c.render_tip(tip, px, (HY, HX))
    return np.maximum(k, -200.0).astype(np.float32)


def draw_tip(rng, px, family=None, mix=MIX):
    """(kernel, family index)."""
    f = int(rng.choice(4, p=mix)) if family is None else FAMILIES.index(family)
    if f == 0:
        return from_params(c.NOMINAL_TIP, px), 0
    if f == 1:
        radius = math.exp(rng.uniform(math.log(2.5), math.log(45)))
        plateau = rng.uniform(1, 25) if rng.random() < 0.4 else 0.0
        return from_params(c.TipParams(radius, rng.uniform(12, 30), plateau), px), 1
    if f == 2:
        _, tips, _ = datasets._sim(fast=False)
        cls = int(rng.integers(1, 5))
        sched, _ = tips.sample_tip_schedule(tips.CLASSES[cls], seed=int(rng.integers(2 ** 31)) + 7_000_000_000, pixel_size_nm=px, n_lines=1024)
        k = int(rng.integers(512, 1024))
        return from_params(c.TipParams.from_auburn(sched[k]), px), 2
    return (free_tip(rng, px), 3) if f == 3 else (pyramid_tip(rng, px), 4)


# ---------------------------------------------------------------- surfaces
def spike_scene(rng, n, px):
    """Spikes, domes and pillars of random size and density; lateral sizes in px, so the scene works at 1 and 5 nm/px."""
    from scipy.ndimage import gaussian_filter
    rough = gaussian_filter(rng.standard_normal((n, n)), rng.uniform(1, 3), mode="wrap")
    s = rough * (rng.uniform(0.03, 0.3) / rough.std())
    cell, top = rng.uniform(38, 110), rng.uniform(6, 26)
    low, spiky = rng.uniform(0.4, 0.9), rng.uniform(0.2, 0.9)
    k = max(1, round(n / cell))
    pitch = n / k
    for iy in range(k):
        for ix in range(k):
            if rng.random() < 0.08:
                continue
            x0, y0 = (ix + rng.uniform(0.2, 0.8)) * pitch, (iy + rng.uniform(0.2, 0.8)) * pitch
            w = rng.uniform(1.5, 5.0) if rng.random() < spiky else rng.uniform(5, 14)
            h = top * rng.uniform(low, 1)
            x1, y1, m = int(x0), int(y0), int(w) + 3
            ys, xs = slice(max(y1 - m, 0), y1 + m + 1), slice(max(x1 - m, 0), x1 + m + 1)
            r = np.hypot(np.arange(n)[xs] - x0, np.arange(n)[ys][:, None] - y0)
            if w <= 5:
                f = h * np.maximum(1 - r / w, 0)
            elif rng.random() < 0.7:
                f = h * (r <= w)
            else:
                f = h * np.sqrt(np.maximum(1 - (r / w) ** 2, 0))
            s[ys, xs] = np.maximum(s[ys, xs], f + 0.2 * s[ys, xs])
    return s


def surface_of(rng, scene, px, n=1024):
    seed = int(rng.integers(2 ** 31)) + 8_000_000_000                # far from every list and every official seed
    surfaces, _, _ = datasets._sim(fast=False)
    if scene == 0:
        z = surfaces.generate_surface(str(rng.choice(surfaces.SURFACE_KINDS)), seed=seed, pixel_size_nm=px, shape=(n, n))
    elif scene == 1:
        z = sparse_surface(str(rng.choice(SPARSE_KINDS)), seed=seed, pixel_size_nm=px, shape=(n, n))
    else:
        z = spike_scene(rng, n, px)
    z = np.rot90(np.asarray(z, np.float64), int(rng.integers(4)))
    return np.ascontiguousarray(z[:, ::-1] if rng.random() < 0.5 else z)


# ---------------------------------------------------------------- imaging
@numba.njit(cache=True)
def _dilate(pad, rowmax, ki, kj, kv, ny, nx, hy, hx):
    out = np.empty((ny, nx))
    for y in range(ny):
        best = np.full(nx, -1e18)
        bound = -1e18
        for p in range(ki.size):
            r, k = y + 2 * hy - ki[p], kv[p]
            if rowmax[r] + k <= bound:
                continue
            c0 = 2 * hx - kj[p]
            for x in range(nx):
                w = pad[r, c0 + x] + k
                if w > best[x]:
                    best[x] = w
            if p < 8 or p % 32 == 0:
                bound = best.min()
        out[y] = best
    return out


def contact(pad, kernel, rows=None):
    """Grey dilation of a padded patch (HY rows, HX columns on every side) with the tip map."""
    ny, nx = pad.shape[0] - 2 * HY, pad.shape[1] - 2 * HX
    lo, hi = rows or (0, ny)
    sub = np.ascontiguousarray(pad[lo:hi + 2 * HY])
    fin = sub[sub > -1e8]
    i, j = np.nonzero(kernel >= -(fin.max() - fin.min()))
    v = kernel[i, j].astype(np.float64)
    o = np.argsort(-v, kind="stable")
    return _dilate(sub, sub.max(1), i[o], j[o], v[o], hi - lo, nx, HY, HX)


def record(ideal, px, rng, loop):
    """(trace, retrace) of a contact image, organisers' way or through the demo's feedback loop."""
    ny, nx = ideal.shape
    if loop:
        from copilot.sim.afm_sim import LoopParams, scan_image
        gains = LoopParams()                                          # a third at the default gains, the rest as an agent may set them
        if rng.random() < 0.67:
            gains = LoopParams(Ki=float(rng.uniform(3000, 12000)), Kp=float(rng.choice([0.0, rng.uniform(0, 0.1)])), setpoint_nm=float(rng.uniform(3, 7)))
        s = scan_image(ideal, pixel_size_nm=px, line_rate_hz=float(rng.uniform(1.5, 12.0)), loop=gains, scan_seed=int(rng.integers(2 ** 31)))
        return s["height_trace"], s["height_retrace"]
    _, _, twin = datasets._sim(fast=False)
    import auburn_fast
    q = twin.sample_confounders(int(rng.integers(2 ** 31)))
    rate = 1.0 if px >= 5 else rng.uniform(1.5, 2.5)
    across = 2 * (int(rng.integers(0, 1024 - nx + 1)) + np.arange(nx)) / 1023 - 1
    out = []
    for back in (False, True):
        z = auburn_fast.parachute(ideal, q.parachute_nm_per_px * 2.0 / rate, back)
        out.append(z + q.tilt_x_nm * across + q.bow_x_nm * across ** 2 + q.sensor_noise_nm * rng.standard_normal(ideal.shape))
    return out


def windows(job):
    """job = (stream, number, windows, family or None, scene or None[, options]). -> dict of arrays, one row per window.
    options (training only): "mix" (shares of the families), "scenes" (shares of the scene kinds), "min_relief" (nm); default: the night run's."""
    stream, number, n, family, scene = job[:5]
    opt = job[5] if len(job) > 5 else {}
    if str(datasets.REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(datasets.REPO / "scripts"))
    numba.set_num_threads(1)
    rng = np.random.default_rng([1313, stream, number])
    sc = int(rng.choice(3, p=opt.get("scenes", (0.25, 0.2, 0.55)))) if scene is None else SCENES.index(scene)
    px = 1.0 if rng.random() < (0.75 if sc == 2 else 0.5) else 5.0
    z = surface_of(rng, sc, px)
    big = np.pad(z, ((HY, HY), (HX, HX)), constant_values=-1e9)
    out = {k: [] for k in ("x", "map", "relief", "px", "family", "scene", "after")}
    tries = 0
    while len(out["x"]) < n and tries < 4 * n:
        tries += 1
        r0, c0 = int(rng.integers(0, z.shape[0] - CONTEXT + 1)), int(rng.integers(0, z.shape[1] - WIDTH + 1))
        pad = big[r0:r0 + CONTEXT + 2 * HY, c0:c0 + WIDTH + 2 * HX]
        onset = 0 if rng.random() < 0.5 else int(rng.integers(1, CONTEXT - 15))
        seen = pad[onset:]
        seen = seen[seen > -1e8]
        relief = float(seen.max() - seen.min())
        if relief < opt.get("min_relief", 2.0):
            continue
        tip, f = draw_tip(rng, px, family, opt.get("mix", MIX))
        ideal = contact(pad, tip, (onset, CONTEXT))
        if onset:
            before = from_params(c.NOMINAL_TIP, px) if rng.random() < 0.75 else draw_tip(rng, px, "round")[0]
            ideal = np.concatenate([contact(pad, before, (0, onset)), ideal])
        tr, rt = record(ideal, px, rng, rng.random() < (0.6 if sc == 2 else 0.2))
        x = prepare(tr, rt, CONTEXT - 1, 0)
        if not np.isfinite(x).all():
            continue
        for k, val in zip(out, (x, tip.astype(np.float16), min(relief, MAX_DEPTH), px, f, sc, CONTEXT - onset)):
            out[k].append(val)
    return {k: np.asarray(v) for k, v in out.items()}


# ---------------------------------------------------------------- measures of a tip map (numpy, no truth needed)
def half_widths(k, px, depth):
    """(left, right, front, back) distance in nm from the apex (centre) to where the tip is `depth` lower; nan if outside the map."""
    out = []
    for line in (k[HY, HX::-1], k[HY, HX:], k[HY::-1, HX], k[HY:, HX]):
        below = np.flatnonzero(line < -depth)
        if not below.size:
            out.append(np.nan)
            continue
        i = int(below[0])
        a, b = float(line[i - 1]), float(line[i])
        out.append((i - 1 + (a + depth) / max(a - b, 1e-9)) * px)
    return np.array(out)


def lean(k, px, high=1.5, deep=6.0):
    """Middle of the cross-section `deep` below the apex minus the middle of the one `high` below, (du, dv) in nm: 0 for any round tip."""
    v, u = np.mgrid[-HY:HY + 1, -HX:HX + 1] * px
    a, b = k > -high, k > -deep
    return np.array([u[b].mean() - u[a].mean(), v[b].mean() - v[a].mean()])


def self_check():
    rng = np.random.default_rng(0)
    surfaces, tips, twin = datasets._sim(fast=False)
    # 1. the imaging is the organisers' for one of their tips, trace rows away from the edge of the kernel's reach
    z = surfaces.generate_surface("beads", seed=3, pixel_size_nm=1.0, shape=(CONTEXT, WIDTH)).astype(np.float64)
    st = tips.TipState(radius_nm=12.0, second_apex=(9.0, -4.0, 1.0, 3.0))
    k = np.maximum(c.render_tip(c.TipParams.from_auburn(st), 1.0, (HY, HX)), -200).astype(np.float32)
    want = twin.dilate_rows(z, [st] * CONTEXT, 1.0, half_width=HY)
    k[:, :HX - HY] = -200; k[:, HX + HY + 1:] = -200                 # their kernel is square
    got = contact(np.pad(z, ((HY, HY), (HX, HX)), constant_values=-1e9), k)
    assert np.abs(got - want).max() < 1e-3, np.abs(got - want).max()
    print("dilation = organisers' dilate_rows, also in direction")
    # 2. tips: valid kernels, lopsided in every direction equally often
    for px in (1.0, 5.0):
        ks = [free_tip(rng, px) for _ in range(400)]
        assert all(k.max() == 0 == k[HY, HX] and np.isfinite(k).all() for k in ks)
        w = np.array([half_widths(k, px, 5.0) for k in ks])
        lr, fb = w[:, 1] - w[:, 0], w[:, 3] - w[:, 2]
        print(f"{px:g} nm/px: right-left {np.nanmean(lr):+.1f} +- {np.nanstd(lr):.1f} nm, back-front {np.nanmean(fb):+.1f} +- {np.nanstd(fb):.1f}; "
              f"|difference| >= 5 nm in {np.nanmean(np.abs(lr) >= 5):.0%} / {np.nanmean(np.abs(fb) >= 5):.0%}; open {np.isnan(w).any(1).mean():.0%}")
        assert abs(np.nanmean(lr)) < 4 * np.nanstd(lr) / 20 and abs(np.nanmean(fb)) < 4 * np.nanstd(fb) / 20
    r = from_params(c.TipParams(12.0), 1.0)
    assert np.allclose(np.ptp(half_widths(r, 1.0, 5.0)), 0) and np.allclose(lean(r, 1.0), 0)
    # 3. windows: repeatable, all scenes
    windows((9, 0, 1, None, None))
    for sc in SCENES:
        t = time.perf_counter()
        ds = [windows((9, i, 8, None, sc)) for i in range(4)]
        dt = time.perf_counter() - t
        n = sum(len(d["x"]) for d in ds)
        print(f"{sc}: {n} windows in {dt:.1f} s ({1000 * dt / max(n, 1):.0f} ms each, one thread), relief "
              f"{np.concatenate([d['relief'] for d in ds]).round(0)[:8]}")
    a, b = windows((9, 1, 3, None, None)), windows((9, 1, 3, None, None))
    assert all(np.array_equal(a[k], b[k]) for k in a) and a["x"].shape[1:] == (2, CONTEXT, WIDTH)
    print("all checks passed")


if __name__ == "__main__":
    self_check()
