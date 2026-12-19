"""Owner-run, analytic fixture only. No random state or case files."""
from time import perf_counter
import numpy as np
import kernel18 as k
import simple19 as s
import snapshot20 as snap


def _direct(m, p):
    # Checker-only known constants. The predictor receives none of them.
    gamma = .9825
    sources = np.where(np.arange(40)%3, 1.05, .95)
    t = np.arange(int(p[-1, 0])+1)
    command = np.interp(t, *p.T)
    rate = m['r']*gamma
    a = np.exp(-rate)
    b = gamma*(m['U'].T @ (m['n'].S*sources))
    mass = -np.expm1(-rate)
    heat = np.zeros((len(t), len(rate)))
    for j in range(1, len(t)):
        inc = command[j-1]*mass/rate + (command[j]-command[j-1])*(rate-mass)/rate**2
        heat[j] = a*heat[j-1]+b*inc
    later = np.exp(-np.outer(np.arange(1, 1801), rate))*heat[-1]
    corners = np.vstack((heat, later)) @ m['U'][m['ids']].T
    rho = np.exp(-1./np.array([1.2, 1.9, 2.6, 3.3]))
    for j in range(1, len(corners)):
        corners[j] = rho*corners[j-1]+(1.-rho)*corners[j]
    return corners, rate, heat[-1]


def check(m, g=None):
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    if g is None:
        g = s.prepare(m)
    p = np.array([[0., 0.], [37., 9.], [103., 9.], [186., 0.], [234., 0.],
                  [295., 6.], [314., 6.], [407., 0.], [445., 0.]])
    H = int(p[-1, 0])
    for design in (p, p[:-1], p[:4], np.array([[0., 0.], [33., 0.]])):
        eight, anchor = (snap.epochs(design, key) for key in snap.PLANS)
        assert len(eight) == 8 and np.all(np.diff(eight)>0) and eight[0]>0
        assert np.isin(eight, anchor).all() and s._programme(design)[3] in eight
        assert np.array_equal(anchor, s._programme(design)[2][1:])
    y0, rates, terminal = _direct(m, p)
    cold = np.array([.041, -.048, .032, -.021])
    B = s._bounds(g.core, p, 1801)
    pair, one, four = (1, 3), (3,), (0, 1, 2, 3)
    for error in (.001, .003):
        y = y0+cold+error*np.where(np.indices(y0.shape).sum(0)%2, -1., 1.)
        full = s.predict(g, p, y, cold, error)
        def run(ch, plan, indices=None, reports=None, last=1800, bounds=B):
            i = snap.epochs(p, plan) if indices is None else indices
            obs = y[i][:, ch] if reports is None else reports
            return snap.predict(g, p, i, obs, cold[list(ch)], error, plan, last,
                                channels=ch, bounds=bounds)
        ix = snap.epochs(p, 'eight')
        anchor4 = run(four, 'anchor')
        anchor2 = run(pair, 'anchor')
        before = perf_counter()
        eight2 = run(pair, 'eight')
        elapsed = perf_counter()-before
        eight1 = run(one, 'eight')
        for a,b in ((full,anchor4), (anchor4,anchor2), (anchor2,eight2), (eight2,eight1)):
            assert np.isfinite(a).all() and np.isfinite(b).all()
            assert a.shape == b.shape == (1801,) and np.all(a <= b+1.e-9)
        np.testing.assert_allclose(eight2, run((3, 1), 'eight'), rtol=1.e-12, atol=1.e-10)
        # No pivot means no pair tests. No measurements means only a public box.
        no_pivot = run(pair, 'eight', ix[ix != 103])
        blank = run(pair, 'eight', np.array([], dtype=int))
        assert np.all(eight2 <= no_pivot+1.e-9) and np.all(no_pivot <= blank+1.e-9)
        # At every earlier wait, a later impossible report is irrelevant.
        point = int(ix[-1]-H)
        bad = y[ix][:,pair].copy()
        bad[-1, 0] += 1000.
        poisoned = run(pair, 'eight', reports=bad)
        np.testing.assert_allclose(poisoned[:point], eight2[:point], rtol=1.e-12, atol=1.e-10)
        assert np.isposinf(poisoned[point:]).all()
        prefix = run(pair, 'eight', ix[:-1], last=point-1, bounds=None)
        np.testing.assert_allclose(prefix, eight2[:point], rtol=1.e-12, atol=1.e-10)
        # A full path, duplicate channel, or cold tick cannot masquerade as a subset.
        for channels, pr, idx in ((pair,y,ix), ((1,1),bad,ix), (pair,bad,np.r_[0, ix[1:]])):
            try:
                run(channels, 'eight', idx, pr)
            except ValueError:
                continue
            raise AssertionError("Invalid sparse report accepted")
        waits = np.array([0, 1, 3, 19, 47, 107, 221, 458, 652, 1800])
        for delay in (0., 1.89, 38.1, 159.4, 2087.):
            state = terminal*np.exp(-np.outer(k.FIRST+waits+delay, rates))
            load = state @ (m['U'].T @ m['D'])
            worst = np.linalg.norm(abs(load @ m['A'])+.05*abs(load) @ abs(m['A']), axis=1)
            assert np.all(worst <= anchor4[waits])
        print("PASS times, sparse labels, omission, nesting, conflict and mechanical box",
              error, "K. One two-probe eight-report call with shared bounds in ms",
              round(elapsed*1000., 4))


if __name__ == '__main__':
    import rescan15
    check(rescan15.setup())
