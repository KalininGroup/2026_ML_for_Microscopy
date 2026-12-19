"""Optional deterministic check for the study owner. No draws or trial files."""
from time import perf_counter
import numpy as np
import kernel18 as k


def _direct(m, p, gamma, fractions):
    # Independent one-second recurrence for a deterministic input, then
    # post-programme decay. The checker alone knows the chosen coefficients.
    rate = m["r"]*gamma
    U = m["U"]
    amplitude = gamma*(U.T @ (m["n"].S*fractions))
    u = np.interp(np.arange(int(p[-1, 0])+1), *p.T)
    state = np.zeros((len(u), len(rate)))
    rho = np.exp(-rate)
    q = -np.expm1(-rate)
    for j in range(1, len(u)):
        force = u[j-1]*q/rate+(u[j]-u[j-1])*(rate-q)/rate**2
        state[j] = rho*state[j-1] + amplitude*force
    terminal = state[-1]
    after = np.exp(-np.outer(np.arange(1., 1801.), rate))*terminal
    temperatures = np.vstack((state, after)) @ U[m['ids']].T
    lag = np.exp(-1./np.array([1.2, 1.9, 2.6, 3.3]))
    for j in range(1, len(temperatures)):
        temperatures[j] = lag*temperatures[j-1]+(1.-lag)*temperatures[j]
    return temperatures[-1801:], rate, terminal


def check(m):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    g = k.prepare(m)
    p = np.array([[0., 0.], [35., 12.], [116., 12.], [161., 0.],
                  [184., 0.], [227., 7.], [277., 7.], [338., 0.]])
    nominal, _, _ = _direct(m, p, 1., np.ones(40))
    curves = k._temperatures(g, p, len(nominal))
    mid = int(np.argmin(abs(g.gamma-1.)))
    assert np.max(abs(curves[:, mid]-nominal)) < 2.e-8
    # A strict interior multiplier tests the rate interpolation enclosure.
    index = 5
    gamma = .5*(g.gamma[index]+g.gamma[index+1])
    source = np.where(np.arange(40)%3, 1.05, .95)
    rise, rate, terminal = _direct(m, p, gamma, source)
    cold = np.array([.041, -.048, .032, -.021])
    error = .001*np.where(np.indices(rise.shape).sum(0)%2, -1., 1.)
    y = rise+cold+error
    t0 = perf_counter()
    out = k.predict(g, p, y, cold, details=True)
    elapsed = perf_counter()-t0
    alone = k.command(g, p)
    np.testing.assert_allclose(out['command'], alone, rtol=1.e-12, atol=1.e-12)
    assert not np.any(out['conflict'])
    assert np.all(out['screened'] <= alone+1.e-12)
    assert np.all(np.diff(out['surviving_bins']) <= 0)
    bins = k._bins(g, p, len(y))
    # For each of these real exposure times, maximize exactly over all
    # eighteen mechanical coefficients using the box support formula.
    w = np.array([0, 1, 3, 4, 13, 33, 117, 331, 682, 1204, 1800])
    for extra in (0., 1.883, 3.999, 78.21, 159.2, 2087.):
        z = terminal*np.exp(-np.outer(k.FIRST+w+extra, rate))
        load = z @ (m['U'].T @ m['D'])
        xyz = np.abs(load @ m['A']) + .05*np.abs(load) @ np.abs(m['A'])
        exact = np.linalg.norm(xyz, axis=1)
        assert np.all(exact <= bins[w, index])
        assert np.all(exact <= out['screened'][w])
    # A later impossible reading cannot affect earlier commands.
    poisoned = y.copy()
    poisoned[81] += 1000.
    replaced = k.predict(g, p, poisoned, cold)
    np.testing.assert_array_equal(replaced[:81], out['screened'][:81])
    assert np.isposinf(replaced[81:]).all()
    np.testing.assert_allclose(k.predict(g, p, y[:81], cold), replaced[:81],
                               rtol=1.e-12, atol=1.e-12)
    print("PASS direct recurrence, rate interior, noise, load box, tail and causal conflict")
    print("One full paired bound call in ms", round(elapsed*1000., 4))


if __name__ == '__main__':
    import rescan15
    check(rescan15.setup())
