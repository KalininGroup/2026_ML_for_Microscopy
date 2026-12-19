"""One AFM image taken while the instrument drifts: raster, distortion, and the two corrections."""
import numpy as np
from scipy.interpolate import LinearNDInterpolator

SIZE, N, LINE = 900., 256, 4.0                     # nm, pixels, s per line (trace + retrace): 1024 s per image


def surface(x, y):
    """Reference height (nm): square pads 150 nm wide, pitch 300 nm, 20 nm high, with one pad of double height."""
    e = lambda u: 1 / (1 + np.exp(-(75 - np.abs((u + 150) % 300 - 150)) / 5)); h = 20 * e(x - 150) * e(y - 150)
    i, j = np.floor(x / 300), np.floor(y / 300); return h * np.where((i == 1) & (j == 1), 2, 1)


def raster(size=SIZE, n=N, line=LINE):
    """Commanded x, y and time of each pixel (trace only, first half of each line)."""
    c = (np.arange(n) + .5) * size / n; X, Y = np.meshgrid(c, c); t = np.arange(n)[:, None] * line + (np.arange(n) + .5)[None] / n * line / 2
    return X, Y, t


def image(t_img, t, d, t0):
    """Apparent height of each pixel. d = tip minus sample (nm) at times t; zero at the start of the image."""
    X, Y, _ = raster(); D = [np.interp(t_img + t0, t, d[:, k]) - np.interp(t0, t, d[:, k]) for k in range(3)]
    return surface(X + D[0], Y + D[1]) - D[2], D


def correct(Z, P):
    """Put every pixel where the predicted drift P says it was taken, and add the predicted height drift."""
    X, Y, _ = raster(); f = LinearNDInterpolator(np.column_stack([(X + P[0]).ravel(), (Y + P[1]).ravel()]), (Z + P[2]).ravel()); return f(X, Y)
