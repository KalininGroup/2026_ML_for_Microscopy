"""Semi-automatic grain boundary maps of series HH and CC.

The course of each boundary is read by eye from contrast-enhanced topography of the
first and last five frames and given below as waypoints (x, y in um, aligned window).
A least-cost path then follows the strongest edge within CORRIDOR pixels of the
waypoints. Lines whose position changes between the first and last frames are twin
walls and are not listed.

class "clear": fixed line in both topographies with grain-boundary junction angles;
"likely": probably a grain boundary, evidence insufficient (8: course uncertain, 10: only a
short piece is in view); "twin region": fixed line that runs along a twin direction and is
more likely the edge of a twin region inside one grain. Only EBSD could settle these.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_gradient_magnitude
from skimage.draw import line
from skimage.feature import hessian_matrix, hessian_matrix_eigvals
from skimage.graph import route_through_array

from load import PROCESSED, ROOT, load
from register import align, common_window, drift_shifts

CORRIDOR = 5
HH = {
    1: ("clear", [(0.0, 8.62), (1.2, 8.96), (2.6, 9.28), (4.1, 9.65)]),
    2: ("clear", [(4.1, 9.65), (4.8, 8.92), (5.35, 8.5), (6.2, 7.58), (6.6, 6.7), (6.85, 5.5)]),
    3: ("clear", [(6.85, 5.5), (7.1, 5.47), (8.2, 5.2), (9.9, 4.87)]),
    4: ("clear", [(6.85, 5.5), (6.2, 4.55), (5.55, 3.75), (5.0, 3.0)]),
    5: ("clear", [(5.0, 2.95), (5.27, 2.4), (6.15, 1.1), (6.87, 0.0)]),
    6: ("clear", [(5.0, 2.97), (4.0, 2.97), (2.95, 2.98), (2.2, 2.82), (1.5, 2.65)]),
    7: ("clear", [(1.5, 2.65), (1.25, 2.9), (0.65, 3.5), (0.0, 4.03)]),
    8: ("likely", [(1.5, 2.65), (1.2, 1.95), (0.6, 1.1), (0.0, 0.45)]),
    9: ("twin region", [(4.95, 2.9), (4.6, 2.05), (4.0, 1.25), (3.0, 0.0)]),
    10: ("likely", [(4.1, 9.65), (4.22, 9.84)]),
    11: ("twin region", [(2.2, 8.08), (2.6, 8.3), (3.0, 8.33), (3.35, 7.95), (3.53, 7.42),
                       (2.9, 7.72), (2.2, 8.08)]),
    12: ("twin region", [(1.7, 6.18), (2.3, 5.95), (2.92, 5.68), (2.9, 5.2), (2.4, 5.0),
                       (1.8, 4.95), (1.25, 5.4), (1.7, 6.18)]),
}
# CC: one triple junction. The branch to the right is followed only as far as it can be told apart from
# twin edges; beyond about 0.7 um from the junction it is not traced.
CC = {
    1: ("clear", [(0.0, 2.22), (0.05, 2.2), (0.5, 1.85), (1.0, 1.4), (1.35, 1.05)]),
    2: ("clear", [(1.35, 1.05), (1.31, 0.5), (1.28, 0.0)]),
    3: ("likely", [(1.35, 1.05), (1.6, 1.22), (1.95, 1.42)]),
}
BOUNDARIES = {"HH": HH, "CC": CC}
COLORS = {"clear": "#ff2020", "likely": "#ffb000", "twin region": "#00c8ff"}


def local_contrast(img, scale=15):
    d = img - gaussian_filter(img, scale)
    return d / np.sqrt(gaussian_filter(d ** 2, scale) + 0.05)


def edge_strength(first, last):
    """Edges and ridges present in both topographies, scaled to [0, 1]."""
    out = []
    for c in (local_contrast(first), local_contrast(last)):
        ridge = np.abs(hessian_matrix_eigvals(
            hessian_matrix(c, sigma=1.5, use_gaussian_derivatives=False))).max(0)
        e = gaussian_gradient_magnitude(c, 1.5)
        out.append(e / np.percentile(e, 98) + ridge / np.percentile(ridge, 98))
    both = np.sqrt(out[0] * out[1])
    return np.clip(both / np.percentile(both, 99), 0, 1)


def trace(points, strength, px):
    """Pixel path (rows, cols) through the waypoints, kept inside the corridor."""
    ny, nx = strength.shape
    p = np.rint(np.array(points)[:, ::-1] / px).astype(int)
    p = np.clip(p, 0, [ny - 1, nx - 1])
    guide = np.zeros(strength.shape, bool)
    for a, b in zip(p[:-1], p[1:]):
        guide[line(*a, *b)] = True
    cost = 0.05 + (1 - strength) ** 2
    cost[distance_transform_edt(~guide) > CORRIDOR] = 1e4
    # Open lines: only the two ends are fixed. Closed outlines: every waypoint is fixed,
    # otherwise the second half could retrace the first.
    stops = list(p) if (p[0] == p[-1]).all() else [p[0], p[-1]]
    path = [route_through_array(cost, a, b, fully_connected=True, geometric=True)[0]
            for a, b in zip(stops[:-1], stops[1:])]
    return np.concatenate(path)


def main(tag):
    s, m = load(tag)
    lines = BOUNDARIES[tag]
    shifts, _ = drift_shifts(s["height"])
    win = (slice(None),) + common_window(shifts)
    h = align(s["height"] * 1e9, shifts)[win]
    px = m.pixel_m[0] * 1e6
    first, last = h[:5].mean(0), h[-5:].mean(0)
    strength = edge_strength(first, last)
    rng = np.random.default_rng(0)

    label = np.zeros(first.shape, np.uint8)
    paths = {}
    print("id class      length(um)  edge strength on path / shifted copies")
    for i, (cls, pts) in lines.items():
        q = paths[i] = trace(pts, strength, px)
        label[q[:, 0], q[:, 1]] = i
        ref = []
        for _ in range(200):       # same shape, displaced by 8 to 25 pixels
            t = rng.uniform(0, 2 * np.pi)
            z = np.rint(q + rng.uniform(8, 25) * np.array([np.sin(t), np.cos(t)])).astype(int)
            ok = ((z >= 0) & (z < first.shape)).all(1)
            if ok.mean() > 0.5:
                ref.append(strength[tuple(z[ok].T)].mean())
        length = np.hypot(*np.diff(q, axis=0).T).sum() * px
        print(f"{i:2d} {cls:10s} {length:6.2f}   {strength[tuple(q.T)].mean():.2f} / {np.mean(ref):.2f}")
    np.save(PROCESSED / f"{tag}_boundaries.npy", label)

    plt.rcParams.update({"font.family": "Arial", "font.size": 13})
    fig, ax = plt.subplots(2, 2, figsize=(15, 15.4), layout="constrained", sharex=True, sharey=True)
    ext = [0, first.shape[1] * px, 0, first.shape[0] * px]
    for c, (img, name) in enumerate(((first, "First frames"), (last, "Last frames"))):
        for r in range(2):
            ax[r, c].imshow(local_contrast(img), cmap="gray", vmin=-2.5, vmax=2.5,
                            origin="lower", extent=ext)
        ax[0, c].set_title(name)
        for i, q in paths.items():
            col = COLORS[lines[i][0]]
            ax[1, c].plot((q[:, 1] + 0.5) * px, (q[:, 0] + 0.5) * px, color=col, lw=2)
            y, x = q[len(q) // 2 if not (tag == "HH" and i in (11, 12)) else len(q) // 4] * px
            ax[1, c].annotate(str(i), (x, y), xytext=(12, 4), textcoords="offset points",
                              color=col, fontsize=17, fontweight="bold")
        ax[1, c].set_xlabel("x (µm)")
        ax[c, 0].set_ylabel("y (µm)")
    ax[1, 1].set(xlim=ext[:2], ylim=ext[2:])
    used = {c for c, _ in lines.values()}
    fig.legend(handles=[Line2D([], [], color=v, lw=3, label=k.capitalize()) for k, v in COLORS.items() if k in used],
               loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(ROOT / "figures" / f"{tag.lower()}_boundaries_check.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    for t in BOUNDARIES:
        main(t)
