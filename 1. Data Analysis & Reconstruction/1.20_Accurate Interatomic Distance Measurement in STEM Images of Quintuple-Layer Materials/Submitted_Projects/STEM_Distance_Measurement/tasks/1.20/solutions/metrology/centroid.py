import numpy as np


def moment(P, h):
    # For Gaussian targets, the full peak has less quantization bias than a 3-sample parabola.
    # Weight a local first moment with an additional Gaussian to suppress other columns.
    grid = np.arange(-9, 10)
    dy, dx = np.meshgrid(grid, grid, indexing="ij")
    a, b = np.rint(P).astype(int).T
    X = a[:, None] + dx.ravel()
    Y = b[:, None] + dy.ravel()
    good = (X >= 0) & (X < 256) & (Y >= 0) & (Y < 256)
    I = h[np.clip(Y, 0, 255), np.clip(X, 0, 255)].clip(min=0) * good
    q = P.copy()
    for _ in range(3):
        x, y = q.T
        z = (X - x[:, None]) ** 2 + (Y - y[:, None]) ** 2
        w = I * np.exp(-z / 25)
        q = np.c_[(X * w).sum(1), (Y * w).sum(1)] / w.sum(1)[:, None]
    return np.where(good.all(1)[:, None], q, P)
