"""The crystal seen through a few pixels. Everything here uses only the observed pixels (values and positions), never a completed image."""
import pathlib
import numpy as np
from PIL import Image
from scipy.optimize import minimize

ROOT = pathlib.Path(__file__).resolve().parents[2]; D = ROOT / "data/1.25"; N = 1024


def load(i):
    I = np.array(Image.open(D / f"image/{i}.png").convert("L")).astype(np.float32); b = np.loadtxt(D / f"bbox/{i}.txt"); return I, b[:, [2, 1]] * N       # defects as row, column


def fetch(*images):
    """Downloads images and marks from the EMSeek data set (Apache 2.0) if they are not there yet: about 1 MB each."""
    import urllib.request
    for i in images:
        for f in (f"image/{i}.png", f"bbox/{i}.txt"):
            if not (D / f).exists(): (D / f).parent.mkdir(parents=True, exist_ok=True); b = urllib.request.urlopen("https://huggingface.co/datasets/gary23ai/EMSeek/resolve/main/atomic_defects/WSe2/" + f, timeout=60).read(); (D / f).write_bytes(b)


def split():
    """Whole images are kept apart: 60 to develop, 17 to check choices, 30 for the final numbers."""
    k = np.random.default_rng(125).permutation(np.arange(1, 108)); return k[:60], k[60:77], k[77:]


def mask(i, frac, seed=0):
    """The same random pixels for every method."""
    if frac >= 1: return np.ones((N, N), bool)
    m = np.zeros(N * N, bool); m[np.random.default_rng([i, seed, int(frac * 1e6)]).choice(N * N, int(frac * N * N), replace=False)] = 1; return m.reshape(N, N)


def lattice(p, v):
    """Reciprocal vectors (cycles per pixel) of the crystal from scattered pixels p (n, 2), values v: peak of the Fourier sum, then refined on 6 + 6 spots."""
    v = v - v.mean(); Z = np.zeros((N, N), np.float32); Z[p[:, 0], p[:, 1]] = v; w = np.hanning(N); F = np.abs(np.fft.fft2(Z * w[:, None] * w[None])); f = np.fft.fftfreq(N)
    r = np.hypot(f[:, None], f[None]); F[(r < .04) | (r > .09)] = 0; i = np.unravel_index(F.argmax(), F.shape); g0 = np.array([f[i[0]], f[i[1]]])
    R = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    q = slice(None, None, max(1, len(v) // 60000)); P, V = p[q], v[q]
    def spots(G): a, b = G; return np.array([a, b, a + b, 2 * a + b, a + 2 * b, a - b])
    def cost(x, P=P, V=V): return -(np.abs(np.exp(-2j * np.pi * P @ spots(x.reshape(2, 2) * 1e-3).T).T @ V) ** 2).sum() / len(V) ** 2
    G = np.array([g0, R(2 * np.pi / 3) @ g0]) * 1e3; best = min((minimize(cost, (G * s).ravel(), method="Nelder-Mead", options=dict(initial_simplex=(G * s).ravel() + np.vstack([np.zeros(4), .5 * np.eye(4)]), xatol=1e-3, fatol=1e-9, maxiter=600)) for s in (1,)), key=lambda o: o.fun)
    return best.x.reshape(2, 2) * 1e-3


def low(p, k):
    """Smooth functions of position (products of cosines up to order k) for brightness and slow distortions."""
    x = (p + .5) / N; c = [np.cos(np.pi * n * x) for n in range(k + 1)]; return np.stack([c[a][:, 0] * c[b][:, 1] for a in range(k + 1) for b in range(k + 1) if a + b <= k], 1)
