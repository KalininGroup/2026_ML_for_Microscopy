"""Quitarruidos sin entrenamiento para el reto 1.18. Todos: imagen 2D -> imagen 2D; despues va el buscador oficial sin cambios."""
import numpy as np
from scipy import ndimage as nd


def norm(x):
    a, b = np.percentile(x, [1, 99]); return (np.asarray(x, float) - a) / max(b - a, 1e-9)


# ---- ruido: var = g * media + s2 (Poisson + gaussiano), estimado de la propia imagen ----
K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]) / 6.0
def noise_sigma(x):
    """Ruido DONDE HAY COLUMNAS. El ruido depende de la senal: medirlo en toda la imagen mide el fondo oscuro y casi no limpia."""
    m = nd.gaussian_filter(x, 1.5); fg = m > .25 * np.percentile(m, 99)
    return float(np.sqrt((nd.convolve(x, K)[fg] ** 2).mean())) + 1e-9
def noise_line(x, bins=12):
    r2, m = nd.convolve(x, K) ** 2, nd.gaussian_filter(x, 1.5)
    q = np.unique(np.quantile(m, np.linspace(0, 1, bins + 1))); i = np.clip(np.digitize(m, q) - 1, 0, len(q) - 2)
    M = np.array([m[i == k].mean() for k in range(len(q) - 1) if (i == k).sum() > 50])
    V = np.array([r2[i == k].mean() for k in range(len(q) - 1) if (i == k).sum() > 50])
    if len(M) < 3: return 0.0, noise_sigma(x) ** 2
    g, s2 = np.polyfit(M, V, 1)
    if g <= 0: return 0.0, noise_sigma(x) ** 2
    return g, max(s2, (0.02 * np.ptp(x)) ** 2 * 1e-2 - g * min(M.min(), 0))


def gat(f):
    """Estabiliza el ruido Poisson (Anscombe generalizada), aplica f con sigma = 1 y vuelve."""
    def h(x):
        x = norm(x); g, s2 = noise_line(x)
        if g < 1e-6: return f(x)
        z = 2 / g * np.sqrt(np.maximum(g * x + 0.375 * g * g + s2, 0)); d = f(z)
        return (np.maximum(d, 0) ** 2 * g / 4) - 0.375 * g - s2 / g   # inversa algebraica; monotona, no mueve picos
    return h


# ---- repeticion ----
def windows(x, p):
    P = np.pad(x, p // 2, mode="reflect"); return P, np.lib.stride_tricks.sliding_window_view(P, (p, p))


def pca(x, p=9):
    """PCA de todos los parches de la imagen: se queda con los patrones que se repiten y descarta el grano."""
    x = norm(x); P, W = windows(x, p); Y = W.reshape(-1, p * p); m = Y.mean(1, keepdims=True); Y = Y - m; mu = Y.mean(0); Y = Y - mu
    w, V = np.linalg.eigh(Y.T @ Y / len(Y)); s2 = np.median(w[:p * p // 2]); k = max(1, int((w > 2.5 * s2).sum())); V = V[:, -k:]
    Y = (Y @ V * np.maximum(1 - s2 / w[-k:], 0)) @ V.T + mu + m
    o, c, (h, wd) = np.zeros_like(P), np.zeros_like(P), x.shape; Y = Y.reshape(h, wd, p, p)
    for i in range(p):
        for j in range(p): o[i:i + h, j:j + wd] += Y[:, :, i, j]; c[i:i + h, j:j + wd] += 1
    r = p // 2; return (o / c)[r:r + h, r:r + wd]


def bm3d(x):
    from bm3d import bm3d as f
    x = norm(x); return np.asarray(f(x, noise_sigma(x))).reshape(x.shape)


_dino = None
def dino_desc(x, up=4):
    """Rasgos DINOv3 ViT-S/16 de la imagen ampliada x4 (cada bloque = 4 px originales), interpolados a cada pixel."""
    import os, torch, torch.nn.functional as F
    global _dino
    if _dino is None:
        from transformers import AutoModel
        _dino = AutoModel.from_pretrained(os.environ["DINO_DIR"]).eval()
    t = torch.tensor(np.clip(norm(nd.gaussian_filter(x, 1)), 0, 1), dtype=torch.float32)[None, None]
    t = F.interpolate(t, scale_factor=up, mode="bicubic", align_corners=False).clamp(0, 1).repeat(1, 3, 1, 1)
    t = (t - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
    with torch.no_grad(): y = _dino(pixel_values=t).last_hidden_state
    n = (t.shape[-2] // 16, t.shape[-1] // 16); y = y[:, -n[0] * n[1]:].transpose(1, 2).reshape(1, -1, *n)
    y = F.normalize(F.interpolate(y, size=x.shape, mode="bilinear", align_corners=False), dim=1)
    return y[0].permute(1, 2, 0).reshape(-1, y.shape[1]).numpy()


def group_svd(x, search="pixel", p=9, K=40, step=3):
    """Agrupa los K parches mas parecidos y limpia cada grupo a la vez. Solo cambia COMO se buscan los parecidos."""
    x = norm(x); P, W = windows(x, p); h, wd = x.shape; Y = W.reshape(-1, p * p).astype(np.float32)
    ref = (np.arange(0, h, step)[:, None] * wd + np.arange(0, wd, step)).ravel()
    def dist(D): n = (D ** 2).sum(1); return n[ref][:, None] + n[None] - 2 * D[ref] @ D.T
    near = lambda d, k: np.argpartition(d, k, axis=1)[:, :k]
    _, W1 = windows(nd.gaussian_filter(x, 1), p); pix = W1.reshape(-1, p * p).astype(np.float32)   # comparar sobre version suave
    if search == "pixel": idx = near(dist(pix), K)
    elif search == "pca":
        Z = pix - pix.mean(0); w, V = np.linalg.eigh(Z.T @ Z / len(Z)); idx = near(dist(Z @ V[:, -10:]), K)
    elif search == "dino": idx = near(dist(dino_desc(x)), K)
    else:  # dino propone 400, los pixeles eligen K
        c = near(dist(dino_desc(x)), 400); d = np.take_along_axis(dist(pix), c, 1); idx = np.take_along_axis(c, near(d, K), 1)
    idx[:, 0] = np.where((idx == ref[:, None]).any(1), idx[:, 0], ref)
    G = Y[idx]; mu = G.mean(1, keepdims=True); A = G - mu
    w, V = np.linalg.eigh(A @ A.transpose(0, 2, 1)); n0 = 3.5 * np.median(w, axis=1, keepdims=True)    # borde de ruido de CADA grupo, segun Marchenko-Pastur (K/p2 = 0,49)
    g = np.maximum(1 - n0 / np.maximum(w, 1e-12), 0); A = (V * g[:, None]) @ (V.transpose(0, 2, 1) @ A)
    G = (A + mu).reshape(-1, p, p); r, q = np.divmod(idx.ravel(), wd); o, c = np.zeros(P.size), np.zeros(P.size); base = r * P.shape[1] + q
    for i in range(p):
        for j in range(p):
            f = base + i * P.shape[1] + j; o += np.bincount(f, G[:, i, j], P.size); c += np.bincount(f, minlength=P.size)
    o = np.where(c > 0, o / np.maximum(c, 1), P.ravel()).reshape(P.shape); k = p // 2; return o[k:k + h, k:k + wd]


# ---- escala: ancho del punto medido en la imagen (sin metadatos) ----
def spot_sigma(x):
    """Ancho (px) de las columnas a partir de la autocorrelacion; ignora el desfase 0, donde vive el ruido."""
    z = np.clip(norm(x), 0, 1.5); z = z - nd.gaussian_filter(z, min(x.shape) / 10); n = z.shape
    a = np.fft.fftshift(np.fft.irfft2(np.abs(np.fft.rfft2(z, [2 * k for k in n])) ** 2, [2 * k for k in n]))
    yy, xx = np.indices(a.shape); r = np.hypot(yy - n[0], xx - n[1]); R = np.arange(1, min(n) // 3)
    q = np.array([a[(r > k - .5) & (r <= k + .5)].mean() for k in R]); lo = int(np.argmax((np.diff(q) > 0) & (q[:-1] < .3 * q[0]))) or len(q) - 1
    v = (q - q[lo]) / max(q[0] - q[lo], 1e-12); half = int(np.argmax(v < .5))
    if half == 0: return 2.0
    t = R[half - 1] + (v[half - 1] - .5) / max(v[half - 1] - v[half], 1e-9); return float(t / 2.355 * np.sqrt(2))


METHODS = {
    "cruda": lambda x: x, "gauss1": lambda x: nd.gaussian_filter(norm(x), 1), "gauss1.5": lambda x: nd.gaussian_filter(norm(x), 1.5),
    "pca": pca, "pca_poisson": gat(pca), "bm3d": bm3d, "bm3d_poisson": gat(bm3d),
    "grupo_pixel": group_svd, "grupo_pca": lambda x: group_svd(x, "pca"), "grupo_dino": lambda x: group_svd(x, "dino"),
    "grupo_dino_pixel": lambda x: group_svd(x, "dino+pixel"),
}
