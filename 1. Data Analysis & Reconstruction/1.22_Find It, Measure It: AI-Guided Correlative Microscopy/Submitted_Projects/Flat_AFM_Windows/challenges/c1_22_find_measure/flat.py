"""Where to put the slow, high-resolution AFM scans: on flat ground inside each material, once per material plus a control.

The rule comes from a microscopist of the team. Edges, peaks, valleys, scratches and bare substrate are already seen by the electron images, and a tip measures them
badly; two flat places of the same composition teach the same thing. Steps, all from the fast images and the element maps:
1. domains: the regions, grains and islands found by find.py
2. avoid: everything with relief, every other object, and a margin around them
3. windows: the largest squares that fit in what is left of each domain
4. materials: windows of the same composition belong together (film: the EDS sees the silicon below, so the kind of domain is used)
5. measure one window per material and a second one far away; stop when the two agree, else go on, up to five
"""

import numpy as np
from scipy import ndimage as ndi
import find

G = ndi.gaussian_filter
EDGE_UM = 0.10  # kept from every edge seen in the electron images
EDS_EDGE_UM = 0.75  # kept from a border known only from an element map: its pixel (0.44 um on the brass) plus its position error (0.3 um)
MIN_UM, MAX_UM = 0.30, 3.0  # side of a window
NOISE_K = 4.0  # relief: slope signal above the ground by this many scatters
SAME = 0.05  # same material: no element share differs by more than this
AGREE = 1.5  # two roughness values agree within this factor
MOST = 5  # windows per material at most
FILM_N, THICK_N, REGION_N = 12, 4, 6  # windows proposed in one wide domain; a small domain gets one
MATERIAL = ("island", "thick area", "filament", "matrix piece", "bundle")


def relief_signal(d, s=1.5):
    """Size of the slope seen by the quadrants, slow shading removed; without quadrants, of the brightness gradient."""
    if d["q"]:
        q = d["q"]
        t = sum(q.values())
        a = [(q["ne"] + q["sw"] - q["nw"] - q["se"]) / t, (q["nw"] + q["sw"] - q["ne"] - q["se"]) / t]
        return np.hypot(*[G(x, s) - G(x, 25) for x in a])
    gy, gx = np.gradient(G(d["I"], s))
    return np.hypot(gx, gy)


def squares(allowed, cost, p, most, least, n_max):
    """The largest square that fits in the allowed pixels, then the next one that does not overlap; equal sizes by the lowest relief signal."""
    free = allowed.copy()
    out = []
    for _ in range(n_max):
        D = np.minimum(ndi.distance_transform_cdt(np.pad(free, 1), "chessboard")[1:-1, 1:-1], int(round(most / p / 2)) + 1)
        if D.max() - 0.5 < least / p / 2:
            break
        r = int(D.max()) - 1
        c = ndi.uniform_filter(cost, 2 * r + 1)
        y, x = np.unravel_index(np.where(D == D.max(), c, np.inf).argmin(), D.shape)
        out.append((int(y), int(x), r, float(c[y, x])))
        free[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1] = False
    return out


def windows(O, X, d):
    """All flat windows, and the map of what is avoided."""
    px = d["px"]
    p = max(px)
    mask, solid = X["mask"], X["solid"]
    edge, eds_edge, least, most = max(EDGE_UM, 1.5 * p), max(EDS_EDGE_UM, 2 * p), max(MIN_UM, 5 * p), max(MAX_UM, 50 * p if p > 0.3 else 0)
    sig = relief_signal(d)
    g, sd = find.ground(sig[mask])
    far = lambda m: ndi.distance_transform_edt(np.pad(m, 1, mode="edge"), sampling=(px[1], px[0]))[1:-1, 1:-1]
    bad = ndi.binary_opening(sig > g + NOISE_K * sd) | ~mask
    taken = np.zeros(mask.shape, bool)
    D = []
    for o in O:
        if o["cls"] in MATERIAL and o["kind"] in ("small", "grain", "body"):
            D.append((o["cls"], o["mask"], False))
            taken |= o["mask"]
        elif o["kind"] in ("small", "line", "void", "spot", "body", "mount"):
            bad |= o["mask"]
    bad = far(~bad) <= edge
    if solid:
        D += [(o["cls"], o["mask"] & ~taken, True) for o in O if o["kind"] == "region" and not o.get("zone")]
    else:
        D.insert(0, ("film", mask & ~taken & ~bad, False))
    W = []
    for cls, m, region in D:
        a = (far(m) > (eds_edge if region else edge)) & ~bad
        a[:3] = a[-3:] = False
        a[:, :3] = a[:, -3:] = False
        n = REGION_N if region else {"film": FILM_N, "thick area": THICK_N}.get(cls, 1)
        for y, x, r, c in squares(a, sig, p, most, least, n):
            W.append(
                dict(cls=cls, row=y, col=x, half=r, side_um=round((2 * r + 1) * p, 3), x_um=round((x - r) * px[0], 3), y_um=round((y - r) * px[1], 3), relief_signal=round(c / g, 3))
            )
    return W, bad


def materials(W, X, d):
    """Groups of windows of one material, windows that mix two materials (blur of the element map), and windows that are like none."""
    if not X["solid"]:
        g = {}
        for w in W:
            g.setdefault(w["cls"], []).append(w)
        return g, [], [], []
    use = [e for e in d["eds"] if e in X["comp"]["use"] or X["comp"]["share"][e] > 0.001]
    use = [e for e in use if not e.endswith("K_counts")]
    V, K, none = [], [], []
    tot = {e: float(np.nanmean(d["eds"][e])) for e in use}
    for w in W:
        s = np.s_[w["row"] - w["half"] : w["row"] + w["half"] + 1, w["col"] - w["half"] : w["col"] + w["half"] + 1]
        v = np.array([float(d["eds"][e][s].mean()) for e in use])
        if not X["seen"][s].all() or v.sum() <= 0 or sum(tot.values()) <= 0:
            none.append(w)
            continue
        w["share"] = dict(zip(use, (v / v.sum()).round(3).tolist()))
        V.append(v / v.sum())
        K.append(w)
    if not K:
        return {}, [], [], none
    V = np.array(V)
    names = list(dict.fromkeys(w["cls"] for w in K))
    C = {c: np.median(V[[w["cls"] == c for w in K]], 0) for c in names}
    join = []
    for c in sorted(names, key=lambda c: -sum(w["cls"] == c for w in K)):  # kinds of domain with the same composition are one material
        for j in join:
            if np.abs(C[c] - C[j[0]]).max() < SAME:
                j.append(c)
                break
        else:
            join.append([c])
    main = [(next((c for c in j if "-rich" in c), j[0]), np.median(V[[w["cls"] in j for w in K]], 0)) for j in join]
    g, mixed, other = {}, [], []
    for w, v in zip(K, V):
        q = [np.abs(v - c).max() for _, c in main]
        line = [9.0]
        for i, (_, a) in enumerate(main):
            for _, b in main[:i]:
                t = np.clip((v - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
                line.append(np.abs(v - a - t * (b - a)).max())
        if min(q) < SAME:
            g.setdefault(main[int(np.argmin(q))][0], []).append(w)
        else:
            (mixed if min(line) < SAME else other).append(w)
    return g, mixed, other, none


def roughness(h):
    """rms height after a plane is removed, in nm."""
    v, u = np.mgrid[: h.shape[0], : h.shape[1]]
    A = np.c_[u.ravel(), v.ravel(), np.ones(h.size)]
    return float((h.ravel() - A @ np.linalg.lstsq(A, h.ravel(), rcond=None)[0]).std())


def read(stage, w, side, why=""):
    """Scan one window; roughness of its central square of the given side, because roughness grows with the size of the square. None without AFM data."""
    px = stage.px
    n = 2 * w["half"] + 1
    m = stage.measure("height", w["x_um"], w["y_um"], n * px[0], n * px[1], why=why)
    if m["status"] != "ok":
        return None
    k = max(0, int(round((min(m["covered"].shape) - side / max(px)) / 2)))
    h = m["height_nm"]
    return dict(rms_nm=round(roughness(h[k : h.shape[0] - k, k : h.shape[1] - k]), 2), time_s=m["time_s"])


def order(ws):
    """Only windows of at least the median size. First the one with the lowest relief signal, then always the one farthest from those before."""
    s = float(np.median([w["side_um"] for w in ws]))
    left = sorted((w for w in ws if w["side_um"] >= s), key=lambda w: w["relief_signal"])
    out = [left.pop(0)]
    while left:
        d = [min(np.hypot(w["x_um"] - o["x_um"], w["y_um"] - o["y_um"]) for o in out) for w in left]
        out.append(left.pop(int(np.argmax(d))))
    return out, s


class Flat:
    def __init__(self, stage, O, X, d, approach=30.0):
        self.s, self.approach = stage, approach
        self.W, self.bad = windows(O, X, d)
        self.groups, self.mixed, self.other, self.none = materials(self.W, X, d)
        self.has_afm = "height" in stage.info["instruments"]
        self.plan, self.time = {}, 0.0

    def run(self):
        for k, ws in self.groups.items():
            o, side = order(ws)
            got, wished = [], []
            for w in o:
                if len(got) >= MOST or len(got) >= 2 and self.agree(got):
                    break
                r = read(self.s, w, side, f"flat {k}, " + ("first" if not got else "control")) if self.has_afm else None
                if r is None:
                    if len(wished) < 2:
                        wished.append(w)
                    if not self.has_afm and len(wished) == 2:
                        break
                    continue
                got.append(dict(w, **r))
                self.time += r["time_s"] + self.approach
            v = [g["rms_nm"] for g in got]
            say = "no AFM data in this field" if not self.has_afm else "no flat window inside the AFM field" if not v else "one window only" if len(v) == 1 else "settled" if self.agree(got) else "roughness varies inside this material: one value is not enough"
            self.plan[k] = dict(flat_windows=len(ws), square_um=side, measured=got, best_places=o[:2], roughness_nm=round(float(np.exp(np.mean(np.log(v)))), 2) if v else None, range_nm=[min(v), max(v)] if v else None, verdict=say)
        return self

    def agree(self, got):
        """The last two readings, and the mean of all against the last, within the factor."""
        v = np.log([g["rms_nm"] for g in got])
        return bool(abs(v[-1] - v[-2]) <= np.log(AGREE) and abs(v[-1] - v.mean()) <= np.log(AGREE))

    def result(self):
        return dict(
            flat_windows=len(self.W),
            avoided_share=round(float(self.bad.mean()), 3),
            materials=self.plan,
            measured=sum(len(p["measured"]) for p in self.plan.values()),
            time_s=round(self.time),
            mixed_by_blur=len(self.mixed),
            no_eds=len(self.none),
            different=self.other,
        )


def picture(F, path):
    """F: list of (title, fast image, (width, height) um, Flat). Red: avoided. White: flat, skipped. Coloured: measured, or proposed where there is no AFM."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    C = ["#ffb000", "#00b4ff", "#ff4fa3", "#4be08a"]
    n = len(F)
    fig, ax = plt.subplots((n + 1) // 2, min(2, n), figsize=(7 * min(2, n), 7.9 * ((n + 1) // 2)), squeeze=False)
    for a in ax.flat[n:]:
        a.axis("off")
    for a, (title, I, (w, h), P) in zip(ax.flat, F):
        lo, hi = np.nanpercentile(I, [1, 99])
        a.imshow(I, cmap="gray", vmin=lo, vmax=hi, extent=(0, w, h, 0))
        red = np.zeros(P.bad.shape + (4,))
        red[P.bad] = (1, 0.15, 0.1, 0.36)
        a.imshow(red, extent=(0, w, h, 0), interpolation="nearest")
        box = lambda q, **k: a.add_patch(Rectangle((q["x_um"], q["y_um"]), q["side_um"], q["side_um"], fill=False, **k))
        for q in P.W:
            box(q, ec="white", lw=0.8)
        H = []
        for i, (k, p) in enumerate(P.plan.items()):
            for j, q in enumerate(p["measured"] or p["best_places"]):
                box(q, ec=C[i % 4], lw=3, ls="-" if p["measured"] else "--")
                right = q["x_um"] + q["side_um"] > 0.93 * w
                a.annotate(str(j + 1), (q["x_um"] + (0 if right else q["side_um"]), q["y_um"]), ha="right" if right else "left", va="bottom" if q["y_um"] > 0.05 * h else "top", fontsize=12, weight="bold", bbox=dict(fc=C[i % 4], ec="none", pad=1.5))
            H.append(Patch(fc="none", ec=C[i % 4], lw=3, label=k + ("" if p["roughness_nm"] is None else f": {p['roughness_nm']:.1f} nm") + ("" if p["measured"] else " (proposed)")))
        a.set(xlim=(0, w), ylim=(h, 0), xlabel="µm")
        a.set_title(f"{title}: {len(P.W)} flat windows, {sum(len(p['measured']) for p in P.plan.values())} measured", fontsize=13)
        a.legend(handles=H + [Patch(fc="gray", ec="white", label="flat, skipped"), Patch(fc=(1, 0.5, 0.45), label="avoided")], loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
