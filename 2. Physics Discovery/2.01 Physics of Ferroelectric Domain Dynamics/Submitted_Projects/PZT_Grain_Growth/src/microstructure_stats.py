"""How switching relates to grain boundaries, existing domain walls and twins, in HH and CC.

HH: all 39 frames, switching map from switching.py. CC: only frames 0-10 (0 to +5 V), the part of
the first sweep in which both polarization signs are seen; later frames are dominated by a
bias-dependent background (NOTES.md). The CC map is made here with the same method as HH.

Only pixels that start in the unfavored state are used. Pixels that never switched are kept
as "above the maximum bias" (rank statistics), because leaving them out hides the hardest areas.

1 Switching bias against distance to a grain boundary, for three choices of boundary lines.
  Control: the same lines displaced at random (periodic shift, with mirror images).
2 Growth or nucleation: share of newly switched area connected to area already favored.
  Control: the same patches placed at random in the area not yet switched.
3 Switching bias against distance to the nearest domain wall of the first frame.
4 Direction in which the front moves relative to the twin stripes in the topography.
5 Height change in the frame in which a pixel switches, relative to unswitched neighbours.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import (binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter,
                           label)
from scipy.stats import spearmanr

import originstyle as ls
from load import PROCESSED, ROOT, load
from quicklook import signed_response
from register import align, common_window, drift_shifts
from switching import classify

SETS = {"HH": {"1-7": range(1, 8), "1-8, 10": [*range(1, 9), 10], "all lines": range(1, 13)},
        "CC": {"1-2": [1, 2], "1-3": [1, 2, 3]}}
# a point (x, y in um) inside each grain separated by the clear lines
GRAINS = {"HH": {"central": (4.0, 5.0), "right": (7.0, 2.0), "bottom": (2.5, 1.0)},
          "CC": {"left": (0.5, 0.5), "rest": (3.0, 3.0)}}
CC_FRAMES = 11
EDGES = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5])
NRAND = 500


def distance(lines, px):
    return distance_transform_edt(~lines) * px


def rho(a, b):
    return spearmanr(a, b)[0]


def partial(r_ab, r_ac, r_bc):
    return (r_ab - r_ac * r_bc) / np.sqrt((1 - r_ac ** 2) * (1 - r_bc ** 2))


def median_by_distance(d, v, edges=EDGES, least=100):
    out = np.full(len(edges) - 1, np.nan)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        q = (d >= a) & (d < b)
        if q.sum() >= least:
            out[i] = np.median(v[q])
    return out


def displaced(lines, rng, n=NRAND):
    """Copies of the line map, mirrored and shifted periodically by at least 0.1 of the window."""
    ny, nx = lines.shape
    for _ in range(n):
        z = lines[::rng.choice([1, -1]), ::rng.choice([1, -1])]
        yield np.roll(z, (rng.integers(ny // 10, ny - ny // 10),
                          rng.integers(nx // 10, nx - nx // 10)), (0, 1))


def block_interval(a, b, blocks, rng, n=500):
    """95% interval of the rank correlation, resampling 1 um blocks instead of pixels."""
    idx = [np.flatnonzero(blocks == i) for i in np.unique(blocks)]
    out = []
    for _ in range(n):
        j = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        out.append(rho(a[j], b[j]))
    return np.percentile(out, [2.5, 97.5])


def axis_angle(img, grad_sigma, window, mask=None):
    """Structure tensor: direction along the stripes (deg, 0-180) and coherence."""
    gy, gx = np.gradient(gaussian_filter(img, grad_sigma))
    w = np.ones(img.shape) if mask is None else mask.astype(float)
    jxx, jyy, jxy = (gaussian_filter(w * a, window) for a in (gx * gx, gy * gy, gx * gy))
    normal = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    coh = np.hypot(jxx - jyy, 2 * jxy) / (jxx + jyy + 1e-30)
    return (np.degrees(normal) + 90) % 180, coh


def axial_difference(a, b):
    d = np.abs(a - b) % 180
    return np.minimum(d, 180 - d)


def series(tag):
    """Aligned signed response r, height h (frames used only), switching frame k, classes cls,
    bias, pixel size and boundary labels."""
    s, m = load(tag)
    lab = np.load(PROCESSED / f"{tag}_boundaries.npy")
    if tag == "HH":
        z = np.load(PROCESSED / "HH_switching.npz")
        shifts, win = z["shifts"], (slice(None), slice(*z["rows"]), slice(*z["cols"]))
    else:
        shifts, _ = drift_shifts(s["height"])
        win = (slice(None),) + common_window(shifts)
    r = align(signed_response(s, m, tag) * 1e12, shifts)[win]
    h = align(s["height"] * 1e9, shifts)[win]
    bias = m.bias_V.values
    if tag == "CC":
        r, h, bias = r[:CC_FRAMES], h[:CC_FRAMES], bias[:CC_FRAMES]
    # favored = the sign whose area grows under positive bias (in HH negative r)
    sign = 1 if np.mean(r[-1] < 0) > np.mean(r[0] < 0) else -1
    k, _, cls, favored = classify(sign * r)
    if tag == "HH":
        assert sign == 1 and (k == z["k"]).all() and (cls == z["cls"]).all()
    else:
        np.savez_compressed(PROCESSED / "CC_switching.npz", k=k, cls=cls, sign=sign, frames=CC_FRAMES)
    assert lab.shape == cls.shape, (lab.shape, cls.shape)
    print(f"favored = {'negative' if sign == 1 else 'positive'} signed response; frames {len(bias)}, "
          f"{bias[0]:+.1f} to {bias[-1]:+.1f} V")
    print("areas: favored from start %.3f, switched %.3f, never %.3f, unclear %.3f, switched back %.3f"
          % tuple(np.mean(cls == c) for c in range(5)))
    for c, name in ((0, "favored from start"), (2, "never switched")):
        mean = sign * r[:, cls == c].mean(1)
        print(f"  background check, {name}: mean response {mean.min():+.1f} to {mean.max():+.1f} pm "
              f"(stays on one side of zero: {bool((mean > 0).all() or (mean < 0).all())})")
    return r, h, k, cls, bias, m.pixel_m[0] * 1e6, lab, favored


def main(tag):
    rng = np.random.default_rng(0)
    print(f"\n======== {tag} ========")
    r, h, k, cls, bias, px, lab, _ = series(tag)
    n = len(bias)
    ny, nx = cls.shape
    above = bias.max() + 0.5     # stands for "not switched up to the maximum bias"; only its rank matters
    vfull = np.where(cls == 1, bias[np.minimum(k, n - 1)], above)
    use = np.isin(cls, [1, 2])
    yy, xx = np.mgrid[:ny, :nx] * px
    blocks = (yy.astype(int) * 100 + xx.astype(int))[use]
    v = vfull[use]
    print(f"pixels used: {use.mean():.3f} of the image, never switched {np.mean(cls[use] == 2):.2f} of them")

    # 1 grain boundaries ------------------------------------------------------
    print(f"\n1 switching bias against distance to a boundary (never switched = above {bias.max():.1f} V)")
    curves, dist = {}, {}
    for name, ids in SETS[tag].items():
        lines = np.isin(lab, list(ids))
        d = dist[name] = distance(lines, px)
        obs = rho(d[use], v)
        rand, rc = [], []
        for q in displaced(lines, rng):
            dq = distance(q, px)[use]
            rand.append(rho(dq, v))
            rc.append(median_by_distance(dq, v))
        curves[name] = median_by_distance(d[use], v), np.nanpercentile(rc, [2.5, 50, 97.5], axis=0)
        p = (1 + np.sum(np.abs(rand) >= abs(obs))) / (1 + len(rand))
        ci = block_interval(d[use], v, blocks, rng)
        sw = cls[use] == 1
        print(f"  {name:8s} rho {obs:+.2f} (block interval {ci[0]:+.2f} to {ci[1]:+.2f}); displaced lines 95% "
              f"{np.percentile(rand, 2.5):+.2f} to {np.percentile(rand, 97.5):+.2f}, p = {p:.3f}; "
              f"switched only {rho(d[use][sw], v[sw]):+.2f}")
        print("     median per bin", np.round(curves[name][0], 1))
        never = [np.mean(cls[use][(d[use] >= a) & (d[use] < b)] == 2) for a, b in zip(EDGES[:-1], EDGES[1:])]
        print("     never switched per bin", np.round(never, 2))

    # lines widened by 2 px so that small gaps at junctions do not connect two grains
    main_set = next(iter(SETS[tag].values()))
    lines = np.pad(np.isin(lab, list(main_set)), 2, mode="edge")
    grain, _ = label(~binary_dilation(lines, np.ones((3, 3)), iterations=2)[2:-2, 2:-2])
    ids = {g: grain[int(y / px), int(x / px)] for g, (x, y) in GRAINS[tag].items()}
    assert len(set(ids.values())) == len(ids) and 0 not in ids.values(), ids

    # 2 growth or nucleation --------------------------------------------------
    print("\n2 newly switched area against area already favored one frame earlier")
    eight = np.ones((3, 3))
    joined = placed = joined_rand = total = 0
    separate, near, near_rand = [], [], []
    for i in range(1, n):
        new = (cls == 1) & (k == i)
        before = (cls == 0) | ((cls == 1) & (k < i))
        free = ((cls == 1) & (k >= i)) | (cls == 2)
        spots = np.argwhere(free)
        dist_old = distance(before, px)
        near.append(dist_old[new])
        near_rand.append(rng.choice(dist_old[free], new.sum()))
        touching = binary_dilation(before, eight)
        comp, nc = label(new, eight)
        for j in range(1, nc + 1):
            q = np.argwhere(comp == j)
            total += len(q)
            if touching[tuple(q.T)].any():
                joined += len(q)
            else:
                separate.append(len(q))
            for _ in range(200):       # random place with at least 95% of the patch in free area
                t = q - q[rng.integers(len(q))] + spots[rng.integers(len(spots))]
                if (t >= 0).all() and (t < cls.shape).all() and free[tuple(t.T)].mean() >= 0.95:
                    placed += len(q)
                    joined_rand += len(q) * touching[tuple(t.T)].any()
                    break
    near, near_rand = np.concatenate(near), np.concatenate(near_rand)
    print(f"  connected {joined / total:.3f}, random placement {joined_rand / placed:.3f} "
          f"({placed / total:.2f} of the area could be placed)")
    print(f"  separate patches {len(separate)}, median {np.median(separate):.0f} px, largest {max(separate)} px")
    print(f"  within 0.1 um of favored area: {np.mean(near <= 0.1):.2f}, random unswitched pixels {np.mean(near_rand <= 0.1):.2f}")

    # 3 domain walls of the first frame ---------------------------------------
    dw_all = distance(cls == 0, px)
    dw, dg = dw_all[use], dist[next(iter(SETS[tag]))][use]
    print(f"\n3 rank correlation of switching bias with distance to first-frame wall / to boundary {next(iter(SETS[tag]))}")
    rows = {"all": np.ones(use.sum(), bool)}
    rows |= {g: grain[use] == i for g, i in ids.items()}
    for g, q in rows.items():
        a, b, c = rho(dw[q], v[q]), rho(dg[q], v[q]), rho(dw[q], dg[q])
        ci = block_interval(dw[q], v[q], blocks[q], rng)
        cg = block_interval(dg[q], v[q], blocks[q], rng)
        print(f"  {g:8s} n {q.sum():6d}  wall {a:+.2f} ({ci[0]:+.2f} to {ci[1]:+.2f})  boundary {b:+.2f} "
              f"({cg[0]:+.2f} to {cg[1]:+.2f})  partial: wall {partial(a, c, b):+.2f}, boundary {partial(b, c, a):+.2f}")

    # 4 front direction -------------------------------------------------------
    print("\n4 share of front motion within 30 deg of the twin stripes (random 0.33)")
    sw = cls == 1
    h0 = h[:5].mean(0)
    stripe, coh = axis_angle(h0 - gaussian_filter(h0, 15), 1.5, 10)
    for smooth in (2, 4, 8):
        w = np.maximum(gaussian_filter(sw.astype(float), smooth), 1e-6)
        gy, gx = np.gradient(gaussian_filter(np.where(sw, k, 0.0), smooth) / w)
        good = binary_erosion(sw, iterations=3) & (np.hypot(gx, gy) > 0.02) & (coh > 0.3)
        diff = axial_difference(np.degrees(np.arctan2(gy, gx)) % 180, stripe)
        print(f"  smoothing {smooth} px:", ", ".join(
            f"{g} {np.mean(diff[good & (grain == i)] < 30):.2f} (n {np.sum(good & (grain == i))})" for g, i in ids.items()))

    # 5 height ----------------------------------------------------------------
    lags = np.arange(-6, 7) if n > 20 else np.arange(-3, 4)
    zero = int(np.flatnonzero(lags == 0)[0])
    ring = int(round(0.3 / px))
    ev = {g: np.full((n, len(lags)), np.nan) for g in ids}
    wt = {g: np.zeros(n) for g in ev}
    for i in range(1, n):
        new = sw & (k == i)
        later = ((cls == 1) & (k > i + lags[-1])) | (cls == 2)
        for g in ev:
            a = new & (grain == ids[g])
            b = binary_dilation(a, iterations=ring) & later & (grain == ids[g])
            if a.sum() < 30 or b.sum() < 30:
                continue
            wt[g][i] = a.sum()
            for j, lag in enumerate(lags):
                if 1 <= i + lag < n:
                    dh = h[i + lag] - h[i + lag - 1]
                    ev[g][i, j] = dh[a].mean() - dh[b].mean()
    print("\n5 height step (nm per frame) of switching pixels minus unswitched neighbours, by frame relative to switching")
    print("  lag     ", "  ".join(f"{x:+5d}" for x in lags))
    height = {}
    for g in ev:
        ok = np.isfinite(ev[g])
        ww = wt[g][:, None] * ok
        mean = np.nansum(ev[g] * ww, 0) / np.maximum(ww.sum(0), 1)
        se = np.sqrt(np.nansum(ww ** 2 * (ev[g] - mean) ** 2, 0)) / np.maximum(ww.sum(0), 1)
        height[g] = mean, se
        print(f"  {g:8s}", "  ".join(f"{x:+5.2f}" for x in mean), f"| at 0: se {se[zero]:.2f}, frames {ok[:, zero].sum()}, "
              f"positive in {np.sum(ev[g][:, zero] > 0)}")
        jump = ev[g][:, zero + 1] - ev[g][:, zero - 3]   # one frame after minus three frames before
        q = np.isfinite(jump)
        if q.sum() < 3:
            print(f"           too few events for the rise ({q.sum()})")
            continue
        mj = np.average(jump[q], weights=wt[g][q])
        sj = np.sqrt(np.sum((wt[g][q] * (jump[q] - mj)) ** 2)) / wt[g][q].sum()
        print(f"           rise from lag -3 to +1: {mj:+.2f} +- {sj:.2f} nm per frame, positive in {np.sum(jump[q] > 0)} of {q.sum()}")

    # figure ------------------------------------------------------------------
    ls.apply(12)
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 8.4), layout="constrained")
    mid = (EDGES[:-1] + EDGES[1:]) / 2
    for j, (name, (c, band)) in enumerate(curves.items()):
        ax[0, 0].plot(mid, c, "-", marker=ls.MARKERS[j], color=ls.SERIES[j], label=name if name.startswith("all") else f"lines {name}")
    first = next(iter(SETS[tag]))
    band = curves[first][1]
    ax[0, 0].fill_between(mid, band[0], band[2], color="0.88", lw=0, label=f"{first} displaced, 95%")
    ax[0, 0].axhline(bias.max(), **ls.REF)
    ax[0, 0].set(xlabel="Distance to boundary (µm)", ylabel="Median switching bias (V)", ylim=(0, 1.4 * above))
    ax[0, 0].legend(loc="upper right")
    e = np.arange(0, 1.01, 0.1)
    for j, (g, q) in enumerate(rows.items()):
        ax[0, 1].plot((e[:-1] + e[1:]) / 2, median_by_distance(dw[q], v[q], e), "-", marker=ls.MARKERS[j],
                      color=ls.SERIES[j], label=g)
    ax[0, 1].axhline(bias.max(), **ls.REF)
    ax[0, 1].set(xlabel="Distance to first wall (µm)", ylabel="Median switching bias (V)", ylim=(0, 1.4 * above))
    ax[0, 1].legend(loc="upper right")
    e = np.linspace(0, 0.6, 13)
    for q, name, c, f, mk in ((near, "newly switched", ls.K, ls.K, "s"), (near_rand, "random unswitched", ls.R, "w", "o")):
        ax[1, 0].plot(e, [np.mean(q <= x) for x in e], "-" if f != "w" else "--", marker=mk, color=c, mfc=f, label=name)
    ax[1, 0].set(xlabel="Distance to favored area (µm)", ylabel="Cumulative fraction", ylim=(0, 1.3))
    ax[1, 0].legend(loc="upper right")
    for j, (g, (mean, se)) in enumerate(height.items()):
        if not wt[g].any():         # no switching events in this grain
            continue
        ax[1, 1].errorbar(lags, mean, se, fmt="-", marker=ls.MARKERS[j + 1], color=ls.SERIES[j + 1], capsize=3, label=g)
    ax[1, 1].axhline(0, **ls.REF)
    ax[1, 1].set(xlabel="Frames from switching", ylabel="Relative height step (nm)", ylim=(-0.6, 0.8))
    ax[1, 1].legend(loc="upper right")
    for a, t in zip(ax.flat, "abcd"):
        ls.label(a, f"({t})")
    fig.savefig(ROOT / "figures" / f"{tag.lower()}_microstructure_stats.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for t in ("HH", "CC"):
        main(t)
