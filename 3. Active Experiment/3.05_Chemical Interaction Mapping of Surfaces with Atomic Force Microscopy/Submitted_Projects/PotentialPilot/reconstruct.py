"""Reconstruct relative potential from the exported trace alone."""
import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, PchipInterpolator, RBFInterpolator
from scipy.optimize import minimize
from physics import invert
from policy import Z

INDEX = np.arange(6, 195, 4)
QUERY = np.stack(np.meshgrid(INDEX / 10, INDEX / 10), axis=-1)
HEIGHT = np.arange(0, 601, 20)


def estimate_drift(history, sigma_hat):
    """Jointly estimate 3D thermal drift (vx, vy, vz) from z=0 start vs end revisit frames."""
    drift_pts = [r for r in history if r[5] == 'drift_check']
    if len(drift_pts) < 9:
        return 0.0, 0.0, 0.0

    interps, t_refs = [], []
    for z in (0.0, 0.2, 0.45):
        rows = [r for r in history if r[3] == z]
        gold = float(np.mean([r[-1] for r in rows if r[5] == 'gold']))
        obs = [r for r in rows if r[5] in ('coarse', 'refine')]
        t_refs.append(float(np.mean([r[0] for r in obs])))
        pts = np.array([(r[1], r[2]) for r in obs])
        val = np.array([r[-1] - gold for r in obs])
        s = len(pts) * (max(sigma_hat, 0.01) ** 2)
        interps.append(RBFInterpolator(pts, val, kernel='thin_plate_spline', smoothing=s))

    dg = float(np.mean([r[-1] for r in history if r[5] == 'drift_gold']))
    pts1 = np.array([(r[1], r[2]) for r in drift_pts])
    val1 = np.array([r[-1] - dg for r in drift_pts])
    t1 = float(np.mean([r[0] for r in drift_pts]))
    dt0 = max(t1 - t_refs[0], 1.0)

    def pred_at(dx, dy, dz):
        q = pts1 + np.array([dx, dy])
        f0, f1, f2 = interps[0](q), interps[1](q), interps[2](q)
        if dz <= 0.2:
            w = dz / 0.2
            return (1.0 - w) * f0 + w * f1
        w = (dz - 0.2) / 0.25
        return (1.0 - w) * f1 + w * f2

    def loss(p):
        dx, dy, dz = p
        if not (-1.2 <= dx <= 1.2 and -1.2 <= dy <= 1.2 and -0.15 <= dz <= 0.45):
            return 1e9
        res = pred_at(dx, dy, dz) - val1
        return float(np.mean(res * res))

    best_p, best_l = (0.0, 0.0, 0.0), loss((0.0, 0.0, 0.0))
    for dx in np.linspace(-0.8, 0.8, 7):
        for dy in np.linspace(-0.8, 0.8, 7):
            for dz in (0.0, 0.1, 0.2):
                l = loss((dx, dy, dz))
                if l < best_l:
                    best_l, best_p = l, (dx, dy, dz)
    res = minimize(loss, best_p, method='Nelder-Mead', options={'xatol': 0.005, 'fatol': 1e-5})
    dx, dy, dz = res.x
    return float(dx / dt0), float(dy / dt0), float(dz / dt0)


def reconstruct(history, query=QUERY, *, register=True, smooth=True):
    probes = [r for r in history if r[5] == 'probe']
    if len(probes) >= 3:
        sig_d = float(np.std([r[6] for r in probes], ddof=1))
        sig_p = float(np.std([r[7] for r in probes], ddof=1))
        sigma_hat = 0.65 * max(sig_d, sig_p / 0.05)
    else:
        sigma_hat = 0.0

    vx, vy, vz = estimate_drift(history, sigma_hat) if register else (0., 0., 0.)
    q_flat = query.reshape(-1, 2)
    planes, z_actuals = [], []
    for z in Z:
        rows = [row for row in history if row[3] == z]
        gold = np.mean([r[-1] for r in rows if r[5] == 'gold'])
        obs_rows = [r for r in rows if r[5] in ('coarse', 'refine')]
        t_layer = float(np.mean([r[0] for r in obs_rows]))
        xy = np.array([(r[1] + vx * r[0], r[2] + vy * r[0]) for r in obs_rows])
        vals = np.array([r[-1] - gold for r in obs_rows])
        z_actuals.append(z + vz * t_layer)
        if sigma_hat > 0.005:
            s = len(vals) * (sigma_hat ** 2) if smooth else 0.
            interp = RBFInterpolator(xy, vals, kernel='thin_plate_spline', smoothing=s)
            planes.append(interp(q_flat).reshape(query.shape[:2]))
        else:
            planes.append(CloughTocher2DInterpolator(xy, vals)(query))
    z_actuals = np.array(z_actuals)
    planes.append(np.zeros_like(planes[0]))
    z_knots = np.r_[z_actuals, max(7.5, z_actuals[-1] + 0.5)]
    signal = PchipInterpolator(z_knots, planes, extrapolate=True)(np.arange(751) / 100)
    f, u = invert(np.moveaxis(signal, 0, -1), .01, .4, 2080, 28520)
    return u[..., HEIGHT] * 1000, f[..., HEIGHT], np.stack(planes[:-1], axis=-1)
