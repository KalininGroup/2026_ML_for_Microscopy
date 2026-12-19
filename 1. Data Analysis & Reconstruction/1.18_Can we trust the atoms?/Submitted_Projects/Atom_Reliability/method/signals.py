"""Twenty signals per atom, from which the confidence is learned. Names match the trained model.

Four questions: is it visible in the raw image? do other simple methods see it? does it survive a little extra noise?
does it appear when only half of the rows are used? Plus the shape of the spot and of the whole image.
"""
import numpy as np
from atoms_challenge.baseline import predict as official_finder
from scipy import ndimage as nd
from scipy.signal import lfilter
from scipy.spatial import cKDTree

from .evidence import at, background_mask, normalize

REPEATS = 6                     # noisy repetitions; with the two halves, the network runs 8 extra times


def lacunarity(x, size=9):
    m = nd.uniform_filter(x, size)
    return float((m**2).mean() / max(m.mean() ** 2, 1e-300))


def noise_correlation(x, reach=4):
    """How much each pixel of noise resembles its neighbours, measured on the flat background."""
    grain, flat = x - nd.gaussian_filter(x, 5), background_mask(x)
    h, w = x.shape
    out = np.zeros((2 * reach + 1, 2 * reach + 1))
    for dy in range(reach + 1):
        for dx in range(-reach, reach + 1):
            a, b = slice(0, h - dy), slice(dy, h)
            c, d = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
            both = flat[a, c] & flat[b, d]
            out[reach + dy, reach + dx] = out[reach - dy, reach - dx] = (grain[a, c] * grain[b, d])[both].mean() if both.any() else 0
    return out / max(out[reach, reach], 1e-12)


def pca_denoise(x, correlation, p=9):
    """Classic filter: keeps the patch patterns that repeat, after removing the correlation of the noise."""
    i = np.indices((p, p)).reshape(2, -1)
    d = i[:, :, None] - i[:, None, :]
    taper = (1 - abs(d[0]) / 5).clip(0) * (1 - abs(d[1]) / 5).clip(0)
    cov = np.where((abs(d) <= 4).all(0), correlation[(d[0] + 4).clip(0, 8), (d[1] + 4).clip(0, 8)], 0) * taper
    centre = np.eye(p * p) - 1 / p**2
    w, v = np.linalg.eigh(centre @ cov @ centre)
    w = np.maximum(w, 0.1)
    whiten, colour = (v / np.sqrt(w)) @ v.T, (v * np.sqrt(w)) @ v.T
    pad = np.pad(x, p // 2, mode="reflect")
    y = np.lib.stride_tricks.sliding_window_view(pad, (p, p)).reshape(-1, p * p)
    m = y.mean(1, keepdims=True)
    y = (y - m) @ whiten
    mu = y.mean(0)
    y = y - mu
    e, u = np.linalg.eigh(y.T @ y / len(y))
    s2 = np.median(e[: p * p // 2])
    k = max(1, int((e > 2.5 * s2).sum()))
    u = u[:, -k:]
    y = ((y @ u * np.maximum(1 - s2 / np.maximum(e[-k:], 1e-300), 0)) @ u.T + mu) @ colour + m
    total, count, (h, w) = np.zeros_like(pad), np.zeros_like(pad), x.shape
    y = y.reshape(h, w, p, p)
    for a in range(p):
        for b in range(p):
            total[a:a + h, b:b + w] += y[:, :, a, b]
            count[a:a + h, b:b + w] += 1
    r = p // 2
    return (total / count)[r:r + h, r:r + w]


def distance(found, xy, far=6.0):
    return np.minimum(cKDTree(found).query(xy)[0], far) if len(found) else np.full(len(xy), far)


def half_image(x, first):
    """Keeps every second row and fills the others by interpolation: almost a second, independent picture."""
    rows = x[first::2]
    t = (np.arange(x.shape[0]) - first) / 2
    i = np.clip(np.floor(t).astype(int), 0, len(rows) - 2)
    f = np.clip(t - i, 0, 1)[:, None]
    return rows[i] * (1 - f) + rows[i + 1] * f


def signals(ctx, rng):
    """{name: (N,) array}. To add a signal, add a key here and retrain; the model file says which ones it uses."""
    raw, xy, n = ctx.raw, ctx.xy, len(ctx.xy)
    x, clean = normalize(raw), normalize(ctx.cleaned)
    find = lambda image: official_finder(ctx.denoise(image))["xy"]
    s = {"z": at(ctx.evidence, xy), "contraste": at(nd.gaussian_filter(x, 1.5) - nd.gaussian_filter(x, 4), xy),
         "conf_oficial": ctx.official, "brillo": at(clean, xy)}
    s["sobre_entorno"] = s["brillo"] - at(nd.gaussian_filter(clean, 3), xy)
    s["prominencia"] = s["brillo"] - at(nd.minimum_filter(clean, 9), xy)

    correlation = noise_correlation(x)
    s["acuerdo_gauss_oficial"] = distance(official_finder(raw, sigma=1)["xy"], xy)
    s["acuerdo_pca_perfil"] = distance(official_finder(pca_denoise(x, correlation))["xy"], xy)

    trace = float(np.clip(correlation[4, 5], 0, 0.8))       # horizontal trace left by the scan
    grain = np.sqrt(np.maximum(nd.uniform_filter((x - nd.gaussian_filter(x, 1)) ** 2, 11), 0))
    seen, places = np.zeros(n), [[] for _ in range(n)]
    for _ in range(REPEATS):
        extra = lfilter([1.0], [1.0, -trace], rng.standard_normal(x.shape), axis=1) * np.sqrt(1 - trace * trace)
        again = find(x + 0.7 * grain * extra)
        if len(again):
            d, k = cKDTree(again).query(xy)
            seen += d < 2
            for a in np.where(d < 2)[0]:
                places[a].append(again[k[a]])
    s["estabilidad"] = seen / REPEATS
    s["temblor"] = np.array([float(np.linalg.norm(np.std(a, 0))) if len(a) > 1 else 2.0 for a in places])

    halves = [distance(find(half_image(x, first)), xy) for first in (0, 1)]
    s["mitad_peor"], s["mitad_mejor"] = np.maximum(*halves), np.minimum(*halves)
    y = (clean - clean.min()) / max(np.ptp(clean), 1e-9)
    m = nd.uniform_filter(y, 3)
    s["lac_limpia"] = at(nd.uniform_filter(m**2, 3) / (nd.uniform_filter(m, 3) ** 2 + 1e-6), xy)
    nearest = cKDTree(xy).query(xy, 2)[0][:, 1]
    s["vecino_rel"] = nearest / np.median(nearest)
    h, w = raw.shape
    s["borde"] = np.minimum.reduce([xy[:, 0], xy[:, 1], w - 1 - xy[:, 0], h - 1 - xy[:, 1]]).clip(max=12)

    whole = {"im_lac_limpia": lacunarity(np.clip(y, 0, 1)), "im_mitades": float((s["mitad_peor"] < 2).mean()),
             "im_lacunaridad": lacunarity(np.clip(normalize(nd.gaussian_filter(raw, 1)), 0, 1)), "im_rastro": trace, "im_z": float(np.median(s["z"]))}
    return s | {k: np.full(n, v) for k, v in whole.items()}
