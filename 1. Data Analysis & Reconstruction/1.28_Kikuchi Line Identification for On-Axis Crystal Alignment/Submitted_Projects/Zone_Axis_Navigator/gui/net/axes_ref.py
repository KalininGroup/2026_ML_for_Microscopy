"""The all-zone-axes pipeline of Kikuchi_GaAs_all_zone_axes.ipynb as an importable module.

The functions are copied from the notebook with the same numbers, so that the browser version (gui/orient.js)
can be checked against them. Two differences: the CNN runs in numpy (no torch needed), and the microscope
settings are plain module constants. Needs numpy and scipy (scipy only to build the master pattern and the
test images).
"""
import itertools, math
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize

# ---------- microscope (defaults of the notebook's Microscope class) ----------
KV = 300.0
INV_NM_PER_PX = 20 / 52
DISC_PX = 30.2
LATTICE = 5.6533


def wavelength(kv=KV):
    V = kv * 1e3
    return 1.226426 / math.sqrt(V * (1 + 0.97847e-6 * V))


RAD_PER_PX = INV_NM_PER_PX * wavelength()


def rotation(axis, degrees):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    t = math.radians(degrees)
    X = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(t) * X + (1 - math.cos(t)) * X @ X


def axes(alpha_direction):
    a = math.radians(alpha_direction)
    move_alpha, move_beta = np.array([math.sin(a), math.cos(a), 0]), np.array([math.cos(a), -math.sin(a), 0])
    z = np.array([0, 0, 1.0])
    return np.cross(z, move_alpha), np.cross(z, move_beta)


def stage(alpha, beta, alpha_direction=10.4, alpha_gain=0.966):
    wa, wb = axes(alpha_direction)
    return rotation(wa, alpha * alpha_gain) @ rotation(wb, beta)


# ---------- symmetry and zone axes ----------
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
SYMMETRY = [np.array([[s[i] if j == p[i] else 0 for j in range(3)] for i in range(3)], float)
            for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)]
ROTATIONS = [m for m in SYMMETRY if np.linalg.det(m) > 0]
PATCH_AXES = {"001": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "110": ((1, -1, 0), (0, 0, 1), (1, 1, 0)), "111": ((1, -1, 0), (1, 1, -2), (1, 1, 1)), "112": ((1, -1, 0), (1, 1, -1), (1, 1, 2)),
              "103": ((0, 1, 0), (-3, 0, 1), (1, 0, 3)), "113": ((1, -1, 0), (3, 3, -2), (1, 1, 3)), "123": ((1, 1, -1), (-5, 4, -1), (1, 2, 3))}


def family(axis):
    return np.array(sorted({tuple(a * b for a, b in zip(p, s)) for p in itertools.permutations(axis) for s in itertools.product((1, -1), repeat=3)}, reverse=True))


FAMILIES = [(0, 0, 1), (1, 1, 0), (1, 1, 1), (1, 1, 2), (0, 1, 2), (0, 1, 3), (1, 2, 2), (1, 1, 3), (1, 2, 3), (1, 3, 3)]
ZONES = np.array([z for f in FAMILIES for z in family(f)])
ZONES_UNIT = ZONES / np.linalg.norm(ZONES, axis=1)[:, None]


# ---------- master pattern ----------
def build_master(PATCH, size=1400, step=5e-4):
    g = np.arange(size + 1) / size
    U, V = np.meshgrid(g, g, indexing="ij")
    directions = np.stack([np.ones(U.size), U.ravel(), V.ravel()])
    total, weight = np.zeros(U.size), np.zeros(U.size)
    f = RAD_PER_PX / step
    for zone, ax3 in PATCH_AXES.items():
        bands, w = PATCH[f"{zone}_bands"].astype(np.float32), PATCH[f"{zone}_weight"].astype(np.float32)
        ax_x, ax_y, limit = PATCH[f"{zone}_x"], PATCH[f"{zone}_y"], float(PATCH[f"{zone}_limit"])
        median = ndi.median_filter(bands, 5); spread_ = 1.5 * np.median(np.abs(bands - median)) + 1e-9
        bands = np.clip(bands, median - 3 * spread_, median + 3 * spread_)
        to_index = lambda sx, sy: [(sx - ax_x[0]) / (ax_x[1] - ax_x[0]), (sy - ax_y[0]) / (ax_y[1] - ax_y[0])]
        t = np.arange(-.30, .30 + step / 2, step); X, Y = np.meshgrid(t, t, indexing="ij"); n = np.sqrt(1 + X**2 + Y**2)
        flat = ndi.map_coordinates(bands, to_index(X / n, Y / n), order=1, mode="nearest"); ok = np.hypot(X, Y) / n < limit; flat[~ok] = np.median(flat[ok])
        flat = ndi.gaussian_filter(flat, 1.5 * f); flat = flat - ndi.gaussian_filter(flat, 14 * f)
        edge = np.tan(np.arcsin(limit)) - .012; frame_ = [unit(v) for v in ax3]
        for S in SYMMETRY:
            R = np.array([S.T @ v for v in frame_]); c = R @ directions; front = c[2] > .5
            x, y = np.where(front, c[0] / np.where(front, c[2], 1), 9), np.where(front, c[1] / np.where(front, c[2], 1), 9); r = np.hypot(x, y); k = np.where(r < edge)[0]
            if len(k) < 50: continue
            q = 1 / np.sqrt(1 + r[k]**2)
            value = ndi.map_coordinates(flat, [(x[k] - t[0]) / step, (y[k] - t[0]) / step], order=1)
            wk = ndi.map_coordinates(w, to_index(x[k] * q, y[k] * q), order=1) * np.clip((edge - r[k]) / .03, 0, 1) + 1e-9
            total[k] += value * wk; weight[k] += wk
    assert (weight > 0).all(), "some directions are not covered"
    face = (total / weight).reshape(U.shape); face = (face + face.T) / 2
    return np.clip(face / face.std(), -6, 8).astype(np.float32)


class MasterPattern:
    def __init__(self, face): self.face, self.n = np.asarray(face, np.float32), face.shape[0] - 1

    def __call__(self, d):
        a = np.abs(d); largest = a.max(-1); k = a.argmax(-1)
        b = np.take_along_axis(a, ((k + 1) % 3)[..., None], -1)[..., 0] / largest; c = np.take_along_axis(a, ((k + 2) % 3)[..., None], -1)[..., 0] / largest
        x, y = np.maximum(b, c) * self.n, np.minimum(b, c) * self.n
        i, j = np.minimum(x.astype(np.int32), self.n - 1), np.minimum(y.astype(np.int32), self.n - 1); f, g = (x - i).astype(np.float32), (y - j).astype(np.float32); F_ = self.face
        return (F_[i, j] * (1 - f) + F_[i + 1, j] * f) * (1 - g) + (F_[i, j + 1] * (1 - f) + F_[i + 1, j + 1] * f) * g


# ---------- clean-up, orientations ----------
def clean(image, center):
    a = image * 5e4 / np.percentile(image, 99.95)
    log_image = np.log(ndi.gaussian_filter(a, 1.5) + 40)
    yy, xx = np.indices(a.shape); ring = np.hypot(xx - center[0], yy - center[1]).astype(int); count = np.bincount(ring.ravel())
    ring_mean = ndi.gaussian_filter1d(np.bincount(ring.ravel(), log_image.ravel()) / count, 2)
    h = log_image - ring_mean[ring]
    ring_std = ndi.gaussian_filter1d(np.sqrt(np.bincount(ring.ravel(), (h**2).ravel()) / count), 3)
    h = h - ndi.gaussian_filter(h, 14)
    return np.clip(h / (ring_std[ring] + .03), -2.5, 2.5).astype(np.float32)


def orientation(beam, angle=0.0):
    n = unit(beam); t = np.array([0, 0, 1.0]) if abs(n[2]) < .9 else np.array([1.0, 0, 0]); x = unit(np.cross(t, n))
    return rotation((0, 0, 1), angle) @ np.array([x, np.cross(n, x), n])


def misorientation(A, B):
    return min(math.degrees(math.acos(max(-1, min(1, (np.trace(A @ S @ B.T) - 1) / 2)))) for S in ROTATIONS)


def beam_error(A, B):
    return min(math.degrees(math.acos(max(-1, min(1, (A @ S)[2] @ B[2])))) for S in ROTATIONS)


def all_beam_directions(step):
    n = int(4 * math.pi / math.radians(step)**2); i = np.arange(n) + .5; z = 1 - 2 * i / n; p = i * math.pi * (3 - math.sqrt(5)); r = np.sqrt(1 - z * z)
    d = np.c_[z, r * np.cos(p), r * np.sin(p)]; return d[(d[:, 0] >= d[:, 1] - 1e-3) & (d[:, 1] >= np.abs(d[:, 2]) - 1e-3)]


class Dictionary:
    ANGLES, FREQUENCIES = 256, 96

    def __init__(self, MASTER, step=.42):
        R, K = DISC_PX, RAD_PER_PX
        soft = MasterPattern(ndi.gaussian_filter(MASTER.face, 3 * K * MASTER.n * 1.35))
        self.rings = np.arange(2 * R + 2, 4 * R, 5.); t = 2 * np.pi * np.arange(self.ANGLES) / self.ANGLES
        self.x, self.y = (self.rings[:, None] * np.cos(t)).ravel(), (self.rings[:, None] * np.sin(t)).ravel()
        rays = np.c_[self.x * K, self.y * K, np.ones(len(self.x))]; self.ring_weight = np.sqrt(self.rings / self.rings.mean())[:, None]
        self.beams = all_beam_directions(step); self.base = np.array([orientation(b) for b in self.beams])
        self.spectra = np.concatenate([self.spectrum(soft(np.einsum("pj,djk->dpk", rays, self.base[k:k+200]))) for k in range(0, len(self.beams), 200)])

    def spectrum(self, values):
        P = values.reshape(-1, len(self.rings), self.ANGLES); P = (P - P.mean(-1, keepdims=True)) * self.ring_weight
        return np.fft.rfft(P / np.sqrt((P**2).sum((-1, -2), keepdims=True)), axis=-1)[..., :self.FREQUENCIES].astype(np.complex64)

    def correlation(self, H, center, subset=None):
        rows = np.arange(len(self.beams)) if subset is None else subset
        sampled = ndi.map_coordinates(ndi.gaussian_filter(H, 3), [center[1] + self.y, center[0] + self.x], order=1)
        X = np.einsum("drf,rf->df", self.spectra[rows].conj(), self.spectrum(sampled)[0]); X[:, 0] = 0
        return rows, np.fft.irfft(np.pad(X, ((0, 0), (0, self.ANGLES // 2 + 1 - self.FREQUENCIES))), self.ANGLES, axis=-1)

    def candidates(self, H, center, number, subset=None):
        rows, C = self.correlation(H, center, subset); found = []
        for k in np.argsort(C.max(1))[::-1][:number * 4]:
            G = rotation((0, 0, 1), 360 * C[k].argmax() / self.ANGLES) @ self.base[rows[k]]
            if all(misorientation(G, other) > 1.1 for other in found): found.append(G)
            if len(found) >= number: break
        return found


# ---------- CNN in numpy ----------
CLASS_BEAMS = all_beam_directions(2.5)
N_RINGS, N_ANGLES = 24, 256
CNN_RINGS = np.linspace(2 * DISC_PX + 2, 4 * DISC_PX, N_RINGS); CNN_ANGLES = 2 * np.pi * np.arange(N_ANGLES) / N_ANGLES
CONV = [((5, 7), (2, 2)), ((3, 5), (2, 2)), ((3, 5), (2, 2)), ((3, 5), (1, 1)), ((3, 5), (3, 2)), ((1, 5), (1, 1)), ((1, 5), (1, 1))]


def gelu(x):
    from scipy.special import erf
    return 0.5 * x * (1 + erf(x / math.sqrt(2)))


def cnn_forward(sd, x):
    """x: (rings, angles) normalised input -> logits (classes,). sd: state dict of OrientationCNN."""
    x = np.asarray(x, np.float64)[None]
    for i, (k, s) in enumerate(CONV):
        W = sd[f"f.{i}.c.weight"].astype(np.float64); kh, kw = k
        x = np.concatenate([x[..., -(kw // 2):], x, x[..., :kw // 2]], -1) if kw // 2 else x
        x = np.pad(x, ((0, 0), (kh // 2, kh // 2), (0, 0)))
        win = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(1, 2))[:, ::s[0], ::s[1]]      # C, H', W', kh, kw
        y = np.einsum("chwij,ocij->ohw", win, W)
        g, b, m, v = (sd[f"f.{i}.b.{n}"].astype(np.float64) for n in ("weight", "bias", "running_mean", "running_var"))
        y = (y - m[:, None, None]) / np.sqrt(v[:, None, None] + 1e-5) * g[:, None, None] + b[:, None, None]
        x = gelu(y)
    x = x.mean(1); z = np.concatenate([x.max(-1), x.mean(-1)])
    z = gelu(sd["h.0.weight"] @ z + sd["h.0.bias"]); return sd["h.3.weight"] @ z + sd["h.3.bias"]


def cnn_input(H, center):
    x = center[0] + np.outer(CNN_RINGS, np.cos(CNN_ANGLES)); y = center[1] + np.outer(CNN_RINGS, np.sin(CNN_ANGLES))
    P = ndi.map_coordinates(H, [y, x], order=1).astype(np.float32)
    P = P - P.mean(-1, keepdims=True); return P / P.std(ddof=1)


# ---------- fit ----------
class Pixels:
    def __init__(self, step, leave_out=None):
        R, K = DISC_PX, RAD_PER_PX; n = int(4 * R) // step * step; g = np.arange(-n, n + 1, step)
        x, y = [v.ravel() for v in np.meshgrid(g, g)]; r = np.hypot(x, y); keep = (r > 2 * R) & (r < 4 * R)
        if leave_out is not None: keep &= ((np.degrees(np.arctan2(y, x)) + 405) % 360) // 90 != leave_out
        self.x, self.y, r = x[keep], y[keep], r[keep]; self.ring = ((r - 2 * R) // 8).astype(int); self.count = np.bincount(self.ring)
        rays = lambda shift: np.c_[self.x * (1 + shift / r) * K, self.y * (1 + shift / r) * K, np.ones(len(r))]
        self.rays, self.outer, self.inner = rays(0), rays(3), rays(-3)

    def normalise(self, v):
        v = v - (np.bincount(self.ring, v) / self.count)[self.ring]; return v / np.linalg.norm(v)


FINE, COARSE = Pixels(2), Pixels(4); SECTORS = [Pixels(3, k) for k in range(4)]
TWINS = [rotation(v, 60) for v in ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1))]


def match(MASTER, G, measured, pixels):
    bands = pixels.normalise(MASTER(pixels.rays @ G)); edges = pixels.normalise(MASTER(pixels.outer @ G) - MASTER(pixels.inner @ G))
    a, b, c = bands @ measured, edges @ measured, bands @ edges
    return math.sqrt(max((a*a - 2*a*b*c + b*b) / (1 - c*c + 1e-6), 0)) if a > 0 else 0.0


def fit(MASTER, G, measured, pixels, size=.25):
    turn = lambda q: rotation((1, 0, 0), q[0]) @ rotation((0, 1, 0), q[1]) @ rotation((0, 0, 1), 3 * q[2]) @ G
    best = None
    for s in ((-.05, .05) if size < .2 else (0.,)):
        start = np.array([s, s, 0.]); simplex = start + size * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.5]])
        r = minimize(lambda q: -match(MASTER, turn(q), measured, pixels), start, method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=.001, fatol=1e-6, maxiter=250))
        if best is None or r.fun < best.fun: best = r
    return turn(best.x), -best.fun


def sample(H, center, pixels): return pixels.normalise(ndi.map_coordinates(H, [center[1] + pixels.y, center[0] + pixels.x], order=1))


# ---------- test images (section 9 of the notebook) ----------
def test_image(TEST, material, zone, k, angle, rng, size=321):
    K, R = RAD_PER_PX, DISC_PX; c = size // 2; yy, xx = np.mgrid[:size, :size]; r = np.hypot(xx - c, yy - c)
    ax3 = np.array([unit(v) for v in PATCH_AXES[zone]]); sx, sy = TEST[f"{material}_{zone}_dir"][k]
    G = orientation(np.array([sx, sy, np.sqrt(1 - sx*sx - sy*sy)]) @ ax3, angle)
    d = np.c_[(xx - c).ravel() * K, (yy - c).ravel() * K, np.ones(size * size)] @ G; d = d / np.linalg.norm(d, axis=1)[:, None] @ ax3.T
    ax_x, ax_y = TEST[f"{material}_{zone}_x"], TEST[f"{material}_{zone}_y"]; P = ndi.gaussian_filter(TEST[f"{material}_{zone}"][k].astype(np.float32), .7)
    I = ndi.map_coordinates(P, [(d[:, 0] - ax_x[0]) / (ax_x[1] - ax_x[0]), (d[:, 1] - ax_y[0]) / (ax_y[1] - ax_y[0])], order=1, mode="nearest").reshape(size, size)
    image = 20000 * (r < R) + 500 * I / np.median(I[(r > 2 * R) & (r < 2.3 * R)]) + 20
    return np.clip(ndi.gaussian_filter(image, .8) + rng.normal(0, 9, image.shape) * np.sqrt(image), 0, None), np.array([c, c]), G


def test_set(TEST):
    """The 56 test images of the notebook, with the same random numbers (seed 5, same order)."""
    rng = np.random.default_rng(5); out = []
    for material in ("GaAs", "AlGaAs"):
        for zone in PATCH_AXES:
            for k in range(4):
                image, c, G = test_image(TEST, material, zone, k, rng.uniform(0, 360), rng)
                out.append(dict(material=material, zone=zone, k=k, image=image, center=c, G=G))
    return out


# ---------- the full reading of one pattern (section 8 of the notebook) ----------
class Model:
    def __init__(self, face, sd):
        self.MASTER = MasterPattern(face); self.DICT = Dictionary(self.MASTER); self.sd = sd
        self.NEAREST_CLASS = np.max([self.DICT.beams @ (CLASS_BEAMS @ S).T for S in ROTATIONS], axis=0) > math.cos(math.radians(2.2))

    def cnn_directions(self, H, center, best=12):
        z = cnn_forward(self.sd, cnn_input(H, center)); p = np.exp(z - z.max()); p /= p.sum()
        chosen = np.argsort(p)[::-1][:best]
        return np.where(self.NEAREST_CLASS[:, chosen].any(1))[0], CLASS_BEAMS[chosen[0]]

    def read_pattern(self, H, center, guess=None, use_cnn=True, uncertainty=True):
        M = self.MASTER; fine, coarse = sample(H, center, FINE), sample(H, center, COARSE); method = "CNN + fit"
        if guess is not None:
            G, score = fit(M, fit(M, guess, coarse, COARSE, .4)[0], fine, FINE, .1)
            if score > .6: return self.finish(dict(G=G, score=score, lead=np.inf, others=[], method="tracking", accepted=True), H, center, uncertainty)

        def search(subset, number):
            rough = sorted((fit(M, G, coarse, COARSE) for G in self.DICT.candidates(H, center, number, subset)), key=lambda t: -t[1])
            final = sorted((fit(M, G, fine, FINE, .1) for G, _ in rough[:4]), key=lambda t: -t[1])
            final = sorted(final + [fit(M, final[0][0] @ T, fine, FINE, .1) for T in TWINS], key=lambda t: -t[1]); G, score = final[0]
            rest = [t for t in final[1:] + rough[4:] if misorientation(t[0], G) > 1.5]; lead = score / max(max((t[1] for t in rest), default=0), 1e-6)
            return dict(G=G, score=score, lead=lead, others=[t[0] for t in rest if t[1] > .93 * score], accepted=score > .6 or (score > .45 and lead > 1.08))

        result = None
        if use_cnn:
            subset, cnn_beam = self.cnn_directions(H, center); result = search(subset, 10); result["cnn_beam"] = cnn_beam
        if result is None or not result["accepted"]:
            full = search(None, 40); method = "full search" if not use_cnn or full["score"] > result["score"] + .005 else method
            if use_cnn: full["cnn_beam"] = cnn_beam
            result = full if method == "full search" else result
        result["method"] = method
        return self.finish(result, H, center, uncertainty)

    def finish(self, result, H, center, uncertainty):
        result["variants"] = [fit(self.MASTER, result["G"], sample(H, center, p), p, .1)[0] for p in SECTORS] if uncertainty else []
        return result
