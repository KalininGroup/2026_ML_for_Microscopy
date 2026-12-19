import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates

names = ["camLCal", "ellip", "ellipAng"]
y, x = np.indices((256, 256)) - 127.5
radius = np.hypot(x, y)
mask = (radius > 20) & (radius < 113)
x, y = x[mask], y[mask]


def unit(img):
    z = np.sqrt(img.astype(float))
    z -= z.mean()
    return z / np.linalg.norm(z)


def initial(image, ref):
    signal = unit(image[mask])

    def error(p):
        scale, a, b = p
        tx = ((1 - a) * x - b * y) / scale + 127.5
        ty = ((1 + a) * y - b * x) / scale + 127.5
        return unit(map_coordinates(ref, [ty, tx], order=1)) - signal

    start = min(
        ([s, 0.0, 0.0] for s in np.linspace(0.90, 1.10, 41)),
        key=lambda p: np.linalg.norm(error(p)),
    )
    fit = least_squares(
        error, start, diff_step=1e-4, bounds=([0.9, -0.02, -0.02], [1.1, 0.02, 0.02])
    )
    s, a, b = fit.x
    return np.array(
        [s, min(0.04, 2 * np.hypot(a, b)), np.degrees(np.arctan2(b, a)) / 2]
    )


def simulate(tem, p):
    tem.set_profile(dict(tem.profile(), **dict(zip(names, p))))
    tem.set(mode="diff", specimen="au", camera_length_mm=1000, kV=200)
    return tem.acquire().image


def fit(tem, image):
    obs = unit(image[mask])

    def residual(p):
        return unit(simulate(tem, p)[mask]) - obs

    p = initial(image, simulate(tem, [1.0, 0.0, 0.0]))
    print("start", p, flush=True)
    opt = least_squares(
        residual,
        p,
        bounds=([0.9, 0, -90], [1.1, 0.04, 90]),
        diff_step=0.0002,
        max_nfev=32,
    )
    print(
        "fit", opt.x, "similarity", 1 - opt.cost, "converged", opt.success, flush=True
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x
