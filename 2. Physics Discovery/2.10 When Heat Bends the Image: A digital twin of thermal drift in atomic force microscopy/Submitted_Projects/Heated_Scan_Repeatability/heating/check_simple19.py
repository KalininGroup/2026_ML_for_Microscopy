"""Owner-side deterministic checks, no random draws, fitting or files."""
from time import perf_counter
import numpy as np
import simple19 as s
import kernel18 as k


def _direct(m, p, source, gamma, waits):
    # Independent scalar-in-time recurrence for an explicitly specified input.
    end = int(p[-1, 0])
    u = np.interp(np.arange(end+1), *p.T)
    r = m["r"]*gamma
    a = np.exp(-r)
    b = gamma*(m["U"].T @ (m["n"].S*source))
    q = -np.expm1(-r)
    heat = np.zeros((len(u), len(r)))
    for i in range(1, len(u)):
        heat[i] = a*heat[i-1]+b*(u[i-1]*q/r+(u[i]-u[i-1])*(r-q)/r**2)
    later = np.exp(-np.outer(np.arange(1, waits+1), r))*heat[-1]
    corner = np.vstack((heat, later)) @ m["U"][m["ids"]].T
    rho = np.exp(-1./np.array([1.2, 1.9, 2.6, 3.3]))
    for i in range(1, len(corner)):
        corner[i] = rho*corner[i-1]+(1.-rho)*corner[i]
    return corner, r, heat[-1]


def check(m, g=None):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    g = s.prepare(m) if g is None else g
    p = np.array([[0., 0.], [37., 9.], [103., 9.], [186., 0.], [234., 0.],
                  [295., 6.], [314., 6.], [407., 0.]])
    H = int(p[-1, 0])
    source = np.where(np.arange(40)%3, 1.05, .95)
    active = source[m["n"].S > 0.]
    time, jumps, snap, pivot = s._programme(p)
    assert pivot == 103
    # Independently verify the whole source kernel at a rate node.
    j = len(g.core.gamma)//2
    nominal = _direct(m, p, source, g.core.gamma[j], int(s._POST[-1]))[0]
    matrix = sum(jump*g.table[np.maximum(snap-start, 0), j]
                 for start, jump in zip(time, jumps))
    assert np.max(abs(matrix @ active - nominal[snap])) < 1.e-7
    # The actual rate is between two nodes, never supplied to the controller.
    b = max(0, (len(g.core.gamma)-1)//3)
    gamma = .5*(g.core.gamma[b]+g.core.gamma[b+1])
    lagged, r, x = _direct(m, p, source, gamma, 1800)
    baseline = np.array([.041, -.048, .032, -.021])
    error = np.array([.001, .003, .001, .003])
    eps = error*np.where(np.indices(lagged.shape).sum(0)%2, -1., 1.)
    raw = lagged + baseline + eps
    t0 = perf_counter()
    out = s.predict(g, p, raw, baseline, error, details=True)
    elapsed = perf_counter()-t0
    assert not out["conflict"].any() and out["single"].shape == (1801,)
    assert np.all(np.diff(out["surviving_bins"]) <= 0)
    for a, c in (("single", "root_box"), ("root_box", "ratio"),
                 ("ratio", "envelope"), ("envelope", "command")):
        assert np.all(out[a] <= out[c]+1.e-10)
    np.testing.assert_allclose(out["command"], k.command(g.core, p), rtol=1.e-11, atol=1.e-10)
    survived, bound = s._pair(g, p, time, jumps, snap, pivot, raw-baseline, error)
    assert survived[:, b].all() and np.min(bound[:, b]) >= g.root @ active-1.e-10
    # Direct maximization over all 18 mechanical intervals at selected
    # exposure times, including a point beyond the final time mesh.
    w = np.array([0, 2, 31, 95, 201, 344, 579, 701, 1536, 1800])
    for extra in (0., 1.5, 3.999, 119.8, 2087.):
        state = x*np.exp(-np.outer(k.FIRST+w+extra, r))
        load = state @ (m['U'].T @ m['D'])
        maximum = np.linalg.norm(abs(load @ m['A'])+.05*abs(load) @ abs(m['A']), axis=1)
        assert np.all(maximum <= out["single"][w])
    short = s.predict(g, p, raw[:H+106], baseline, error)
    np.testing.assert_allclose(short, out["single"][:106], rtol=1.e-11, atol=1.e-10)
    bad = raw.copy()
    bad[H+106] = np.nan
    result = s.predict(g, p, bad, baseline, error)
    np.testing.assert_array_equal(result[:106], out["single"][:106])
    assert np.isposinf(result[106:]).all()
    bad = raw.copy()
    bad[22] += 1000.
    assert np.isposinf(s.predict(g, p, bad[:H+1], baseline, error)[0])
    print("PASS forward heating, intermediate rate, signed loads, source cap and causal conflicts")
    print("One complete call in milliseconds", round(elapsed*1000., 4))


if __name__ == "__main__":
    import rescan15
    check(rescan15.setup())
