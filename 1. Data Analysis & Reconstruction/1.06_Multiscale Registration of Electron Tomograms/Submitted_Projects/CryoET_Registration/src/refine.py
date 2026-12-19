"""Fit the greyscale residual and select a lateral scale using the challenge SSIM."""

import time

import numpy as np
from contours import CENTER, B, check, planar_ok, ratio, rot, xyz, zscore
from hackathon_alignment import compare, utils
from scipy import ndimage as ndi
from scipy.optimize import minimize

from float_search import raw, write_json


def projection(v):
    # Exact pre-processing from compare_structural_similarity_2d.
    v = v.copy()
    v -= v.min()
    assert v.max() > 0
    v /= v.max()
    return utils.project_stack(compare.equalize_adapthist(v))


def metric(p, q):
    return float(
        compare.structural_similarity(
            p,
            q,
            data_range=max(p.max(), q.max()) - min(p.min(), q.min()),
            gradient=False,
            full=False,
        )
    )


def planes(coeff, T, n, zs, z_origin=0):
    # Cubic interpolation is separable. Precompute 2D evaluations on the upper grid,
    # then combine the original coefficients along Z with the four cubic B-spline weights.
    assert np.all(T[0, 1:3] == 0) and np.all(T[1:3, 0] == 0)
    indices = np.arange(max(0, int(np.floor(np.min(zs))) - 1), int(np.floor(np.max(zs))) + 3)
    assert indices[-1] - z_origin < len(coeff) and indices[0] >= z_origin
    vals = np.empty((len(indices), n, n), "f8")
    for i, k in enumerate(indices):
        ndi.affine_transform(
            coeff[k - z_origin], T[1:3, 1:3], T[1:3, 3], output=vals[i], prefilter=False
        )

    def sample(z):
        weights = np.zeros((len(z), len(indices)))
        for j, r in enumerate(z):
            if r < 0:
                continue
            k = int(np.floor(r))
            u = r - k
            for idx, w in enumerate(
                [
                    (1 - u) ** 3 / 6,
                    (4 - 6 * u * u + 3 * u**3) / 6,
                    (4 - 6 * (1 - u) ** 2 + 3 * (1 - u) ** 3) / 6,
                    u**3 / 6,
                ]
            ):
                weights[j, abs(k - 1 + idx) - indices[0]] += w
        return (weights @ vals.reshape(len(indices), -1)).reshape(-1, n, n).astype("f")

    return sample


def band(a):
    a = a.clip(*np.percentile(a, [0.5, 99.5]))
    v = ndi.gaussian_filter(a, 2.5) - ndi.gaussian_filter(a, 11.0)
    return np.tanh(v / (1.5 * v.std())).astype("f8")


def norm(a):
    a = a - a.mean()
    return a / np.linalg.norm(a)


def fit(m, h):
    m, h = band(m), band(h)
    yi, xi = np.mgrid[36:516:3, 36:516:3]
    group = ((yi - 36) // 120 + (xi - 36) // 120) % 2
    keep = (
        ((yi - 36) % 120 >= 15)
        & ((xi - 36) % 120 >= 15)
        & ((yi - 36) % 120 < 105)
        & ((xi - 36) % 120 < 105)
    )

    def model(sel):
        x, y = xi[sel] - 275.5, yi[sel] - 275.5
        a = norm(h[yi[sel], xi[sel]])

        def zncc(p):
            tx, ty, dr, ds = p
            u = x + 275.5 + tx + (x * ds - y * dr) / 200
            v = y + 275.5 + ty + (y * ds + x * dr) / 200
            return float(a @ norm(ndi.map_coordinates(m, (v, u), order=1)))

        return zncc

    def solve(fun):
        return minimize(
            lambda p: -fun(p),
            np.zeros(4),
            method="L-BFGS-B",
            bounds=[(-10, 10), (-10, 10), (-5.24, 5.24), (-14, 14)],
            options={"ftol": 1e-9, "eps": 2e-4, "gtol": 2e-5, "maxiter": 22, "maxls": 30},
        )

    folds = [model((group == j) & keep) for j in (0, 1)]
    preds = [solve(f).x for f in folds]
    test = lambda pp: float(np.mean([f(p) for f, p in zip(folds, pp[::-1])]))
    zero = np.zeros(4)
    fun = model(np.ones(yi.shape, dtype=bool))
    res = solve(fun)
    tx, ty, dr, ds = res.x
    angle = np.degrees(np.arctan2(dr, 200 + ds))
    rel = np.hypot(200 + ds, dr) / 200
    U = np.eye(4)
    U[1:3, 1:3] = rot(angle) * rel
    U[1:3, 3] = [ty, tx] + CENTER[1:3] - U[1:3, 1:3] @ CENTER[1:3]
    return U, {
        "parameters": res.x.tolist(),
        "delta_deg": angle,
        "scale_factor": rel,
        "start": fun(zero),
        "end": fun(res.x),
        "block_before": test([zero, zero]),
        "block_after": test(preds),
        "at_bound": bool(np.any(np.abs(res.x) >= [9.999, 9.999, 5.239, 13.999])),
        "converged": bool(res.success),
    }


def mean_pair(t, T, coeff):
    ids = np.arange(23, 45)
    zs = T[0, 0] * ids + T[0, 3]
    ok = (zs >= 0) & (zs <= 149)
    ids = ids[ok]
    zs = zs[ok]
    assert len(ids) > 0 and zs.max() < 148
    lo = planes(coeff, T, 552, zs)(zs).mean(0, dtype="f8").astype("f")
    hi = raw(t)[ids].mean(0, dtype="f8").astype("f")
    return hi, lo, ids.tolist()


def refit(t, coeff, base, output):
    check(t, base)
    h, m, layers = mean_pair(t, base, coeff)
    U, diag = fit(m, h)
    T = base @ U
    check(t, T)
    assert np.array_equal(T[0], base[0])
    q = {
        "t": t,
        "mask": base.tolist(),
        "T_zyx": T.tolist(),
        "residual": U.tolist(),
        "layers": layers,
        "fit": diag,
    }
    write_json(output / (t + "_gray.json"), q)
    print("fit", t, diag["start"], diag["end"], diag["at_bound"], ratio(T) / B, xyz(T), flush=True)
    return T


def at_scale(base, u):
    T = base.copy()
    T[1:3, 1:3] *= B * (1 + u / 100) / ratio(base)
    T[1:3, 3] = (base @ CENTER)[1:3] - T[1:3, 1:3] @ CENTER[1:3]
    np.testing.assert_allclose(T @ CENTER, base @ CENTER, rtol=0, atol=1e-9)
    return T


def sweep(t, coeff, T, output):
    start = time.monotonic()
    z = zscore(T)
    assert max(z) < 148
    hp = [projection(v) for v in utils.get_volume_central_thirds(raw(t), 10)]
    values = {}

    def run(k, mat=None):
        if k in values:
            return
        if mat is None:
            mat = at_scale(T, k / 100)
        if not planar_ok(mat):
            return
        m = planes(coeff, mat, 552, z)(z)
        vals = [float(metric(a, projection(b))) for a, b in zip(hp, np.split(m, [11, 21]))]
        values[k] = {
            "pct": k / 100,
            "ratio": ratio(mat),
            "bands": vals,
            "ssim": float(np.mean(vals)),
        }

    def best():
        return max(values, key=lambda k: values[k]["ssim"])

    def dump(stage):
        b = best()
        A = T if b == ref else at_scale(T, b / 100)
        check(t, A)
        ans = {
            "t": t,
            "stage": stage,
            "gray": values[ref],
            "best": values[b],
            "T_zyx": A.tolist(),
            "n": len(values),
            "seconds": time.monotonic() - start,
            "curve": [values[k] for k in sorted(values)],
        }
        write_json(output / (t + "_scale.json"), ans)
        print(
            "scale",
            t,
            stage,
            len(values),
            "sec",
            round(ans["seconds"], 1),
            "SSIM",
            round(values[b]["ssim"], 6),
            "pct",
            round(b / 100, 4),
            flush=True,
        )
        return ans

    ref = 10000 * (ratio(T) / B - 1)
    run(ref, T)
    for k in range(-200, 601, 50):
        run(k)
    dump("coarse")
    mid = round(best() / 50) * 50
    for k in range(mid - 50, mid + 51, 5):
        run(k)
    dump("local")
    peak = round(best() / 5) * 5
    for k in range(peak - 6, peak + 7):
        run(k)
    center = best()
    for k in (10, 25, 50, 100, 200):
        for s in (-1, 1):
            run(center + s * k)
    return dump("complete")
