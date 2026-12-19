"""Progressive serpentine raster and uniform-z subsampling."""
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, PchipInterpolator

from .physics import weights

RASTER_Z = np.array([0, 0.8, 1.8, 3.2, 5, 7.5, 11, 16, 22, 30])


def raster(meter, method, packet, protocol):
    # Interlace three row offsets and then three column offsets, 5x2 new sites.
    u, v = [0, -1, 1][packet // 3], [0, -1, 1][packet % 3]
    x = 0.5 + (np.arange(5) + 0.5 + u/3)*18.9/5
    y = 0.5 + (np.arange(2) + 0.5 + v/3)*18.9/2
    settled = method == "raster"
    knots = RASTER_Z if settled else np.linspace(0, 30, 10)
    for z in knots:
        for row, yy in enumerate(y):
            for col, xx in enumerate(x[::1-2*row]):
                dt = protocol["raster_dwell_s"] if settled else (0.14 if row == col == 0 else 0.04)
                meter.measure(xx, yy, z, dt)


def interpolate(log, xy, heights, probe):
    """Piecewise linear in XY (nearest outside hull), shape-preserving in z."""
    z = np.unique([r.z for r in log])
    planes = []
    for level in z:
        obs = np.array([(r.x, r.y, r.drive) for r in log if r.z == level])
        pred = LinearNDInterpolator(obs[:, :2], obs[:, 2])(xy)
        missing = ~np.isfinite(pred)
        if missing.any():
            pred[missing] = NearestNDInterpolator(obs[:, :2], obs[:, 2])(xy[missing])
        planes.append(pred)
    fine = np.linspace(0, 30, 601)
    curves = PchipInterpolator(z, planes)(fine)
    total = weights(fine, heights, probe) @ curves
    return total
