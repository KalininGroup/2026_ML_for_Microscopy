"""Standalone smoke and known-motion tests. Only candidate, NumPy and SciPy needed."""
import numpy as np
from scipy.optimize import linear_sum_assignment
import candidate

def check(a, k):
    a.flags.writeable = False
    y, v = candidate.predict(a)
    assert y.dtype.kind == 'f' and v.dtype == bool
    assert y.shape == (len(a), k, 2) and v.shape == (len(a), k)
    assert np.isfinite(y[v]).all() and np.isnan(y[~v]).all()
    assert (v[::2] == v[1::2]).all()
    return y, v

def main():
    rng = np.random.default_rng(974)
    for n in (0, 2, 14):
        check(np.zeros((n, 256, 256)), 0)
    check(rng.normal(size=(8, 256, 256)), 0)
    for n in (1, 7):
        try:
            candidate.predict(np.zeros((n,256,256)))
        except ValueError:
            continue
        raise AssertionError("incomplete pair accepted")
    n = 20
    a = rng.normal(size=(n, 256, 256)) * .07 + rng.normal(size=(n, 1, 256)) * .18
    g = np.indices(a.shape[1:])
    xy = np.array([[36, 152], [102, 59], [172, 210]])
    truth = xy + np.linspace([-5., -4.], [6., 5.], n)[:, None]
    def blob(p):
        return np.exp(-((g - p[:, None, None])**2).sum(0) / 50)
    for i, sites in enumerate(truth):
        if 8 <= i < 10:
            continue
        for p in sites:
            a[i] += (1 if i < 10 else -1) * blob(p)
        if i % 2:
            a[i] += 1.4 * blob(sites[0]+[14, 10])
    y, v = check(a, 3)
    assert not v[8:10].any() and v.sum() >= 52
    dist = np.linalg.norm(y[:, :, None] - truth[:, None], axis=-1)
    i, j = linear_sum_assignment(np.nanmedian(dist, axis=0))
    assert np.nanmax(dist[:, i, j]) < 4
    q, ok = candidate.discover(a.astype('f'))
    np.testing.assert_array_equal(ok, v)
    np.testing.assert_allclose(q, y, equal_nan=True, atol=.001)
    # A missing partner is insufficient evidence, even for an otherwise clean map.
    missing = a.copy()
    missing[1::2] = 0
    check(missing, 0)
    print("API and motion smoke passed",int(v.sum()),"of 54 visible. Blank and unpaired K=0.")
if __name__ == '__main__':
    main()
