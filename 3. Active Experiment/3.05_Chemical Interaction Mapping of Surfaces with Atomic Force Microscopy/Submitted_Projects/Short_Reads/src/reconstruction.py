"""Classical interpolation of measured channels, with distances in angstroms."""
import numpy as np
from scipy.interpolate import (LinearNDInterpolator, NearestNDInterpolator,
                               RBFInterpolator, RegularGridInterpolator)
from scipy.spatial import QhullError


def _interpolator(points, values, method):
    if method == "nearest":
        return NearestNDInterpolator(points, values)
    if method == "rbf":
        # Local linear radial kernel. Degree zero allows coplanar neighbours
        # (frequent along a densely sampled approach curve).
        return RBFInterpolator(points, values, kernel="linear", degree=0,
                               neighbors=min(32, len(points)))

    grid = tuple(np.unique(p) for p in points.T)
    shape = tuple(map(len, grid))
    if np.prod(shape) == len(points):
        if method == "cubic" and min(shape) < 4:
            raise ValueError("Cubic interpolation needs >=4 samples per axis")
        table = values.reshape(*shape, 2)  # points already lexicographically sorted
        kwargs = {"solver_args": {"atol": 0., "rtol": 1e-10}} if method == "cubic" else {}
        return RegularGridInterpolator(grid, table, method=method, **kwargs)

    if method == "cubic":
        raise ValueError("Cubic interpolation needs a complete Cartesian grid")
    try:
        linear = LinearNDInterpolator(points, values)
    except QhullError as exc:
        raise ValueError("Scattered linear interpolation needs 3D support") from exc
    nearest = NearestNDInterpolator(points, values)

    def evaluate(q):
        result = linear(q)
        outside = np.isnan(result[:, 0])
        if outside.any():
            result[outside] = nearest(q[outside])
        return result

    return evaluate


def reconstruct(rows, axes, method="linear"):
    """Return (df_Hz, current_nA) volumes in [y,x,z] order.

    Rows contain y_A,x_A,z_A,df_Hz,current_nA,time_s. Repeated observations
    at one command position are averaged. Grid interpolation clips outside
    bounds. Scattered linear uses nearest neighbours outside the convex hull.
    RBF uses 32 neighbours at most and extrapolates beyond observed positions.
    Only final arrays scale with the full output volume.
    """
    if method not in ("nearest", "linear", "cubic", "rbf", "pchip"):
        raise ValueError(f"Unknown method {method!r}")
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 6 or not len(rows) or not np.isfinite(rows).all():
        raise ValueError("Expected nonempty finite n x 6 measurements")
    axes = tuple(np.asarray(a, dtype=float) for a in axes)
    if len(axes) != 3 or any(a.ndim != 1 or not a.size or not np.isfinite(a).all()
                             for a in axes):
        raise ValueError("Expected three finite, nonempty 1D axes")

    points, idx, counts = np.unique(rows[:, :3], axis=0, return_inverse=True,
                                    return_counts=True)
    values = np.column_stack([np.bincount(idx.ravel(), weights=v) / counts
                              for v in rows[:, 3:5].T])
    if method == "pchip":
        from scipy.interpolate import PchipInterpolator
        y,x,z = (np.unique(p) for p in points.T)
        if len(y)*len(x)*len(z) != len(points):
            raise ValueError("Z PCHIP requires a regular XY grid with shared heights")
        table = values.reshape(len(y),len(x),len(z),2)
        profiles = PchipInterpolator(z,table,axis=2)(axes[2])
        Y,X = np.meshgrid(*axes[:2],indexing="ij")
        result = RegularGridInterpolator((y,x),profiles)((Y,X))
        return result[...,0], result[...,1]
    evaluate = _interpolator(points, values, method)
    if isinstance(evaluate, RegularGridInterpolator):
        axes = tuple(np.clip(a, g[0], g[-1]) for a, g in zip(axes, evaluate.grid))
    shape = tuple(map(len, axes))
    size = int(np.prod(shape))
    outputs = np.empty((2, size))
    batch = 4096 if method == "rbf" else 65536
    for start in range(0, size, batch):
        stop = min(start + batch, size)
        indices = np.unravel_index(np.arange(start, stop), shape)
        q = np.column_stack([a[i] for a, i in zip(axes, indices)])
        outputs[:, start:stop] = evaluate(q).T
    return tuple(a.reshape(shape) for a in outputs)


def metrics(pred, ref):
    """Absolute errors in input units. NRMSE is RMSE divided by reference range."""
    pred, ref = np.asarray(pred), np.asarray(ref)
    if pred.shape != ref.shape or not ref.size:
        raise ValueError("Expected matching nonempty arrays")
    sse = sae = peak = 0.
    low, high = np.inf, -np.inf
    for start in range(0, ref.size, 65536):
        region = slice(start, start + 65536)
        target = ref.flat[region].astype(float)
        error = np.abs(pred.flat[region].astype(float) - target)
        if not np.isfinite(error).all():
            raise ValueError("Nonfinite error")
        sse += float(np.sum(error ** 2))
        sae += float(np.sum(error))
        peak = max(peak, float(error.max()))
        low, high = min(low, float(target.min())), max(high, float(target.max()))
    result = dict(rmse=(sse/ref.size)**.5, mae=sae/ref.size, max_abs=peak)
    if high > low:
        result["nrmse"] = result["rmse"] / (high - low)
    return result
