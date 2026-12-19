"""Read one released marker visit, in chronological order, without any case data.

read(v, raw, method="projected", report=None) returns (absolute_xyz, rate).
Use routes6.View(base, route), a plain Study 05 Visit, or pass route= on a
plain Visit. A view supplies the GLOBAL 31 x 31 row-major address at each
sample via v.flat. The timestamp paired with raw[j] is always v.pixels[j].
read(None, survey) returns the original survey fit and no rate.
"""
import numpy as np

from .camera import X, Y
from .slope import PIXEL_SD, RATE_FLOOR, Rate


MIN_ETA = .10                 # Same retained-information floor as Study 05
_ENCOUNTER = np.diag(np.array([1.5, 1.5, .20])**2)
_FORWARD = np.arange(31)
_SIGMA2 = 65.**2


def _patch(v, values):
    rows = np.asarray(v.rows)
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows)
            or rows.min() < 0 or rows.max() > 30 or np.any(rows[1:] <= rows[:-1])):
        raise ValueError("Expected unique marker row IDs in increasing spatial order")
    rows = rows.astype(np.intp, copy=False)
    n = 31 * len(rows)
    if values.shape not in ((n,), (len(rows), 31)):
        raise ValueError("Supply exactly one chronological patch of the selected rows")
    raw = values.reshape(-1)
    raster = (rows[:, None] * 31 + _FORWARD).ravel()
    flat = np.asarray(getattr(v, 'flat', raster))
    if flat.shape != (n,) or flat.dtype.kind not in "iu":
        raise ValueError("Expected one integer address for each sample")
    forward = np.array_equal(flat, raster)
    if forward:
        spatial = raw
    else:
        restore = np.argsort(flat)
        if not np.array_equal(flat[restore], raster):
            raise ValueError("Address list must be a permutation of the paid mask")
        spatial = raw[restore]
    stamps = np.asarray(v.pixels, dtype=float)
    if (stamps.shape != (n,) or not np.isfinite(stamps).all()
            or np.any(stamps[1:] <= stamps[:-1]) or not stamps[0] <= v.center <= stamps[-1]
            or stamps[0] < 0 or int(stamps[-1]) + 1 >= v.release):
        raise ValueError("Expected increasing, released timestamps around the fit center")
    return (raw, spatial.reshape(-1, 31), forward, X.ravel()[flat],
            Y.ravel()[flat], stamps, stamps - v.center)


def _profile(v, raw, spatial, forward, x, y, dt):
    # Delayed import permits use by a runner that extends infer.py.
    from .infer import centroid, locate

    if forward and np.max(abs(dt - (np.arange(len(raw)) + .5 - len(raw)/2)
                              * (4./961.))) < 5.e-13:
        return locate(spatial, v.rows, 'profile')
    guess = centroid(spatial, v.rows)
    if guess is None:
        return None
    p = np.r_[guess, 0.]
    # Same model, six steps and acceptance rules as infer.locate. Only the
    # addresses and the real timestamps are substituted into its Jacobian.
    for _ in range(6):
        xx, yy = x + p[0], y + p[1]
        hill = 8. * np.exp(-(xx**2 + yy**2) / (2. * _SIGMA2))
        A = np.column_stack((-xx*hill/_SIGMA2, -yy*hill/_SIGMA2,
                             np.ones(len(raw)), dt))
        residual = raw - (hill + p[2] + dt*p[3])
        G = A.T @ A
        if not np.isfinite(G).all() or np.linalg.cond(G) > 1.e9:
            return None
        p += np.linalg.solve(G, A.T @ residual)
    return p[:3] if np.isfinite(p).all() and np.max(abs(p[:2])) <= 225. else None


def _linearize(pos, x, y, dt):
    xx, yy = x + pos[0], y + pos[1]
    hill = 8. * np.exp(-(xx**2 + yy**2) / (2. * _SIGMA2))
    gx, gy = -xx * hill / _SIGMA2, -yy * hill / _SIGMA2
    one = np.ones_like(dt)
    profile = np.column_stack((gx, gy, one, dt))
    fit = np.linalg.solve(profile.T @ profile, profile.T)[:3]
    nuisance = np.column_stack((one, gx, gy, dt*gx, dt*gy))
    plane = np.column_stack((x, y)) / 336.
    return hill, fit, nuisance, plane


def _contrast(dt, nuisance):
    beta, _, rank, _ = np.linalg.lstsq(nuisance, dt, rcond=None)
    r = dt - nuisance @ beta
    info = float(r @ r)
    centered = dt - dt.mean()
    eta = info / float(centered @ centered)
    if rank != nuisance.shape[1] or not np.isfinite(eta) or eta < MIN_ETA:
        return None, eta
    return r / info, eta


def _rate(v, stamps, weight, residual, fit, plane):
    # fit is the position influence matrix, not an independent camera.
    value = float(weight @ residual)
    variance = float(PIXEL_SD**2 * (weight @ weight) + RATE_FLOOR**2)
    cross = PIXEL_SD**2 * (fit @ weight)
    loading = np.vstack((fit, weight)) @ plane
    if not (np.isfinite(value) and np.isfinite(variance) and np.isfinite(cross).all()
            and np.isfinite(loading).all()):
        return None
    left = np.floor(stamps).astype(int)
    fraction = stamps - left
    ticks = np.arange(left[0], left[-1] + 2)
    local = left - left[0]
    weights = (np.bincount(local, weight * (1. - fraction), minlength=len(ticks))
               + np.bincount(local + 1, weight * fraction, minlength=len(ticks)))
    return Rate(v.center, v.release, value, variance, cross, loading, ticks, weights)


def _covariance(report, fit, plane):
    # One absolute encounter. A shared survey covariance and any common
    # plane or creep prior belong in the controller, exactly once.
    pixel = PIXEL_SD**2 * (fit @ fit.T)
    report.update(pixel_xyz_covariance=pixel.tolist(),
                  xyz_covariance=(pixel + _ENCOUNTER).tolist(),
                  xyz_plane=(fit @ plane).tolist())


def _joint(v, z, stamps, dt, x, y, plane, position, report):
    """Optional local joint motion fit. Failure leaves the original fit intact."""
    def decline(reason):
        if report is not None:
            report['joint_reason'] = reason
        return None

    # Parameter ordering: x, y, z, vertical speed, lateral speeds, plane.
    p = np.zeros(8)
    p[:3] = position
    J = np.empty((len(z), 8))
    J[:, 2] = 1.
    J[:, 3] = dt
    J[:, 6:] = plane
    converged = False
    try:
        for i in range(7):
            xx, yy = x + p[0] + dt*p[4], y + p[1] + dt*p[5]
            hill = 8. * np.exp(-(xx**2 + yy**2) / (2. * _SIGMA2))
            J[:, 0] = -xx * hill / _SIGMA2
            J[:, 1] = -yy * hill / _SIGMA2
            J[:, 4] = dt * J[:, 0]
            J[:, 5] = dt * J[:, 1]
            G = J.T @ J
            if not np.isfinite(G).all() or np.linalg.cond(G) > 1.e9:
                return decline('ill_conditioned')
            if converged:
                break
            if i == 6:
                return decline('not_converged')
            residual = z - (hill + p[2] + dt*p[3] + plane @ p[6:])
            step = np.linalg.solve(G, J.T @ residual)
            p += step
            if (not np.isfinite(p).all() or
                    np.max(abs(p[:2] + dt[[0,-1], None]*p[4:6])) > 225.):
                return decline('outside_fit_region')
            # Maximum predicted height change in nm. Refresh J at the accepted p.
            converged = np.max(abs(J @ step)) <= 1.e-6
        gain = np.linalg.solve(G, J.T)[:4]
    except np.linalg.LinAlgError:
        return decline('singular')

    fit, weight = gain[:3], gain[3]
    centered = dt - dt.mean()
    eta = float(1. / ((weight @ weight)*(centered @ centered)))
    if not np.isfinite(eta) or eta < MIN_ETA:
        return decline('weak_time_information')
    # Check the linearized cancellation identities before using this inverse.
    if np.max(abs(gain @ J - np.eye(4, 8))) > 1.e-7:
        return decline('inaccurate_inverse')
    rate = _rate(v, stamps, weight, z - hill - p[2], fit, plane)
    if rate is None:
        return decline('nonfinite_rate')
    if report is not None:
        _covariance(report, fit, plane)
        report.update(status='joint', available=True, plane_projected=True,
                      effective_eta=eta, joint_iterations=i, joint_reason='accepted')
    return p[:3].copy(), rate


def read(v, raw, method='projected', report=None, *, route=None):
    """Extract position (nm) and a Study 05 Rate (nm/s) or None for either.

    standard retains Study 05 lateral rejection and the shared plane loading.
    projected additionally rejects both plane slopes if the information floor
    is met, otherwise it uses standard. strict withholds that fallback rate.
    XYZ is unchanged across these methods, including a declined rate.
    joint separately refits XYZ, velocity and plane when supported. It reverts
    to projected (including its standard fallback) on any failed joint check.
    """
    if method not in ('standard', 'projected', 'strict', 'joint'):
        raise ValueError("Unknown marker readout method")
    if route is not None:
        if v is None or hasattr(v, 'route'):
            raise ValueError("Pass route= only with a plain visit")
        from .routes6 import View
        v = View(v, route)
    values = np.asarray(raw, dtype=float)
    if report is not None:
        report.update(method=method, status='position_failed', available=False,
                      plane_projected=False, fallback=False, eta=None,
                      effective_eta=None, pixel_xyz_covariance=None,
                      xyz_covariance=None, xyz_plane=None, joint_reason=None,
                      joint_iterations=None)
    if v is None:
        from .infer import locate
        if values.shape not in ((31, 31), (961,)):
            raise ValueError("Supply a complete survey image")
        position = locate(values.reshape(31, 31), tuple(range(31)), 'profile')
        if report is not None and position is not None:
            dt = (np.arange(961) - 480) * (4./961.)
            _, fit, _, plane = _linearize(position, X.ravel(), Y.ravel(), dt)
            _covariance(report, fit, plane)
            report['status'] = 'survey'
        return position, None

    z, spatial, forward, x, y, stamps, dt = _patch(v, values)
    if not np.isfinite(z).all():
        return None, None
    try:
        position = _profile(v, z, spatial, forward, x, y, dt)
    except np.linalg.LinAlgError:
        return None, None
    if position is None:
        return None, None
    if report is not None:
        report['status'] = 'rate_unavailable'
    if method == 'standard' and forward and report is None:
        from .slope import observe
        return position, observe(spatial, v, position)
    try:
        hill, fit, nuisance, plane = _linearize(position, x, y, dt)
        if report is not None:
            _covariance(report, fit, plane)
        if method != 'standard' or report is not None:
            weight, eta = _contrast(dt, np.column_stack((nuisance, plane)))
            if report is not None:
                report['eta'] = eta
        if method == 'joint':
            if weight is not None:
                result = _joint(v, z, stamps, dt, x, y, plane, position, report)
                if result is not None:
                    return result
            elif report is not None:
                report['joint_reason'] = 'weak_initial_contrast'
            if report is not None:
                report['fallback'] = True
        if method == 'standard' or weight is None:
            if method == 'strict':
                if report is not None:
                    report['status'] = 'declined_plane'
                return position, None
            if method != 'standard' and report is not None:
                report['fallback'] = True
            if forward:
                from .slope import observe
                rate = observe(spatial, v, position)
                if report is not None:
                    _, eta = _contrast(dt, nuisance)
            else:
                weight, eta = _contrast(dt, nuisance)
                rate = None if weight is None else _rate(
                    v, stamps, weight, z - hill - position[2], fit, plane)
            status = 'standard' if method == 'standard' else 'fallback_standard'
        else:
            rate = _rate(v, stamps, weight, z - hill - position[2], fit, plane)
            status = 'projected'
    except np.linalg.LinAlgError:
        return position, None
    if report is not None and rate is not None:
        report.update(available=True, plane_projected=status == 'projected',
                      status=status, effective_eta=eta)
    return position, rate
