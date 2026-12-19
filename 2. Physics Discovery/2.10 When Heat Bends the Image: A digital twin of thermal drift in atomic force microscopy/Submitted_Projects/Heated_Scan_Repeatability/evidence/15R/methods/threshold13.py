"""Family-aware upper envelopes for fixed per-scan alarm thresholds.

No discovery, score fitting, file access, simulation, or random sampling. The caller
freezes the nominee and all named scores before independent assessment. Inputs
contain rivals only. Larger scores alarm; if a score strictly exceeds threshold t
before the first affected release, that presentation cannot be a timely success.

Example (arrays supplied by the study)
    cuts = calibrate(clean_scan_max, cap=.05, calibration_alpha=.01, bins=8)
    result = audit(cuts, previous_max, timely_max, nominee_hit, valid,
                   margin=.10, alpha=.05)

One independent holder per last-axis entry. Reusing a holder across laws, scores
and calibration conditions is OK within each split. Do not pool repeated visits
or repeated perturbations as independent holders. The calibration and assessment
splits must be independent. Each clean condition and each assessment law must be
i.i.d. over holders for the ranks and exact binomial limits, respectively.

A pass concerns only superiority over all named, feasible, deterministic, single
thresholds shared across the specified clean conditions. Check the nominee's own
false-warning risk, absolute sensitivity, latency and costs separately. No threshold
or score is selected from test labels. The test is a conjunction, not simultaneous
permission to advertise a favorable subset. Requires NumPy and scipy.special.
"""
import numpy as np
from scipy.special import bdtrc, betaincinv


def _binary(x, name):
    a = np.asarray(x)
    if a.dtype.kind not in "biuf" or not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{name} must be binary and include every attempt")
    return a.astype(bool, copy=False)


def calibrate(calibration, *, cap=.05, calibration_alpha=.01, bins=8):
    """Build a common lower cut and a clean-only partition for each rival.

    calibration[j,g,i] is the maximum at all permitted looks for rival j on
    independent clean holder i in condition g. Encode invalid clean scans as
    +inf (forced alarm). The nominal comparator threshold is not an input.

    If r is the first rank with Pr[Bin(m,cap)>=r] <= alpha_cal/(J*G), then
    the population *inclusive* tail at the r-th largest score exceeds cap
    except on a calibration event of that probability. This holds with ties
    by super-uniformity of inclusive upper-tail probabilities. The union bound
    covers the whole menu. Any feasible strict threshold must therefore be at
    least the maximum family cutoff. Use only families required by the claim.

    Further edges are descending-rank order statistics on a geometric rank grid
    from r to 1, taking the family maximum at each rank. Duplicate edges create
    empty bins. If the rank is unavailable or its threshold is +inf, fall back
    to an unrestricted lower end for that method. No rival is discarded.
    """
    x = np.asarray(calibration, dtype=float)
    if x.ndim != 3 or min(x.shape) < 1 or np.isnan(x).any():
        raise ValueError("calibration must be [rival, clean condition, holder], no NaNs")
    if not 0 < cap < 1 or not 0 < calibration_alpha < 1:
        raise ValueError("cap and calibration_alpha must be strictly inside (0,1)")
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("bins must be a positive integer")
    j, g, m = x.shape
    tail = calibration_alpha / (j*g)
    # bdtrc(k,n,p) = Pr[Bin(n,p)>k]. r=m+1 is the vacuous rank.
    ok = np.flatnonzero(bdtrc(np.arange(m), m, cap) <= tail)
    rank = int(ok[0]+1) if ok.size else m+1
    ordered = np.sort(x, axis=2)[:, :, ::-1]
    ranks = np.rint(np.geomspace(rank, 1, num=bins)).astype(int)
    ranks[0] = rank
    family = ordered[:, :, np.minimum(ranks, m)-1].copy()
    family[:, :, ranks > m] = -np.inf
    cuts = family.max(axis=1)
    fallback = np.isposinf(cuts[:,0]) | (rank > m)
    cuts[fallback,0] = -np.inf
    edges = np.column_stack((cuts, np.full(j, np.inf)))
    active = edges[:,:-1] < edges[:,1:]
    if not np.all(active.any(axis=1)) or not np.all(edges[:,1:] >= edges[:,:-1]):
        raise ArithmeticError("Invalid threshold partition")
    return dict(edges=edges, active=active, family_cut=family[:,:,0], lower=edges[:,0],
                rank=rank, ranks=ranks, fallback=fallback, cap=cap,
                calibration_alpha=calibration_alpha, tail_per_rival_family=tail,
                calibration_size=m, clean_families=g)


def bin_hits(cuts, previous, timely, valid=None):
    """Return exact per-case existence of a successful threshold in each bin.

    previous, timely and optional valid have shape [J,N] or [J,L,N].
    P is the maximum score at prematurely issued looks, H the maximum at
    affected looks issued in time. Max(empty) = -inf. A look issued after
    the deadline is not in H. Set valid=False for an invalid positive scan.
    For strict alarm score > t the entire set of successful thresholds is
    [P,H). Its intersection with [l,h) is nonempty iff max(P,l)<min(H,h).
    A valid score may be infinite, but never NaN. Returns [J,B,N] or
    [J,B,L,N]. Each case can use its best threshold *within* that bin.
    """
    p, h = np.asarray(previous, float), np.asarray(timely, float)
    e = np.asarray(cuts["edges"], float)
    if (p.shape != h.shape or p.ndim not in (2,3) or min(p.shape) < 1
            or e.ndim != 2 or e.shape[0] != p.shape[0] or e.shape[1] < 2):
        raise ValueError("Expected matched [J,N] or [J,L,N] maxima and the original J partitions")
    if not np.all(e[:,1:] >= e[:,:-1]) or not np.isposinf(e[:,-1]).all():
        raise ValueError("Thresholds must be ordered through +inf")
    if np.isnan(p).any() or np.isnan(h).any():
        raise ValueError("Use -inf for missing looks and valid=False for invalid scans")
    extra = (1,)*(p.ndim-1)
    lo = e[:,:-1].reshape(e.shape[0], -1, *extra)
    hi = e[:,1:].reshape(e.shape[0], -1, *extra)
    hits = np.maximum(p[:,None],lo) < np.minimum(h[:,None],hi)
    if valid is not None:
        valid = _binary(valid, "valid")
        if valid.shape != p.shape:
            raise ValueError("valid must have the same shape as the maxima")
        hits &= valid[:,None]
    return hits


def _lower(k, n, tail):
    """One-sided Clopper-Pearson lower bound, including zero successes."""
    k = np.asarray(k)
    return np.where(k > 0, betaincinv(np.maximum(k,1), n-k+1, tail), 0.)


def audit_bins(cuts, favorable, nominee, *, margin=.10, alpha=.05):
    """Audit a precomputed bin_hits array against a fixed binary nominee.

    Nominee shape is [N] or [L,N], with invalid, late and premature alarms
    already recorded as losses. Its score must be fixed before assessment.
    Numeric arrays wins/losses/rival_hits/gain/lower have shape [J,B] or
    [J,B,L]. Ignore bins flagged inactive when reading individual entries.
    The aggregate limits already exclude empty bins and retain every rival.

    For each bin, L = CP_low(wins) - CP_up(losses), splitting the remaining
    tail probability across the two discordance bounds. They need not be
    independent. Test all laws and bins jointly by requiring *every* L > margin.
    If any one feasible rival threshold violates the margin, its containing
    bin's optimistic hit probability does too. Conditional on good calibration,
    passing all tests requires rejecting at least one specific true null.
    Thus no division by the number of bins or laws for this one conjunction.
    """
    f, a = _binary(favorable, "favorable"), _binary(nominee, "nominee")
    active = _binary(cuts["active"], "active")
    if (a.ndim not in (1,2) or min(a.shape) < 1 or active.ndim != 2
            or min(active.shape) < 1 or f.shape != active.shape + a.shape
            or not np.all(active.any(axis=1))):
        raise ValueError("Expected matched [J,B,(L),N] and [(L),N] outcomes")
    if f[~active].any():
        raise ValueError("An empty bin cannot contain a threshold")
    cal = float(cuts["calibration_alpha"])
    if not 0 < cal < alpha < 1 or not -1 < margin < 1:
        raise ValueError("Require 0 < calibration_alpha < alpha < 1 and -1 < margin < 1")
    n = a.shape[-1]
    wins = (a & ~f).sum(axis=-1)
    losses = (~a & f).sum(axis=-1)
    tail = (alpha-cal)/2.
    low_win = _lower(wins,n,tail)
    high_loss = 1-_lower(n-losses,n,tail)
    lower = low_win - high_loss
    gain = (wins-losses)/n
    eligible = active if a.ndim == 1 else active[:,:,None]
    arm_lower = np.where(eligible,lower,np.inf).min(axis=1)
    law_lower = arm_lower.min(axis=0)
    minimum = float(np.min(law_lower))
    return dict(n=n, wins=wins, losses=losses, rival_hits=f.sum(axis=-1),
                nominee_hits=a.sum(axis=-1), gain=gain, lower=lower, active=active,
                arm_lower=arm_lower, law_lower=law_lower, min_lower=minimum,
                passes=bool(minimum > margin), margin=margin, alpha=alpha,
                tail_per_discordance=tail)


def audit(cuts, previous, timely, nominee, valid=None, *, margin=.10, alpha=.05):
    """Convenience wrapper. See calibrate, bin_hits and audit_bins."""
    favorable = bin_hits(cuts, previous, timely, valid)
    return audit_bins(cuts, favorable, nominee, margin=margin, alpha=alpha)


def self_test():
    """Deterministic rank, crossing, tie and paired-count identities only."""
    from math import comb, fsum
    from itertools import product

    def raises(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Expected invalid input to be rejected")

    if not __debug__:
        raise RuntimeError("Self-tests need assertions")
    # Independent finite-sum binomial tail, including the family union bound.
    m = 100
    cal = np.broadcast_to(np.arange(m), (2,3,m)).astype(float).copy()
    cal[:,1] += 10
    cal[1,2] += 40
    c = calibrate(cal, bins=8)
    tail = lambda r: fsum(comb(m,k)*.05**k*.95**(m-k) for k in range(r,m+1))
    assert tail(c["rank"]) <= .01/6 < tail(c["rank"]-1)
    np.testing.assert_array_equal(c["lower"], m-c["rank"]+np.array([10,40]))
    assert np.all(c["edges"][:,0] == c["family_cut"].max(1))
    assert calibrate(np.zeros((8,1,200)))["rank"] == 21
    assert calibrate(np.zeros((8,1,500)))["rank"] == 42
    assert calibrate(np.zeros((1,1,1)), bins=1)["edges"].tolist() == [[-np.inf,np.inf]]
    c_bad = calibrate(np.full((2,3,100),np.inf))
    assert c_bad["fallback"].all() and np.isneginf(c_bad["lower"]).all()

    # Enumerate every pair of maxima on a tiny grid. One finite test t in
    # each possible nonempty intersection is enough because all cuts are integers.
    values = [-np.inf, -2., -1., 0., 1., 2., 3., np.inf]
    p,h = np.array(list(product(values,repeat=2))).T
    edges = np.array([[-np.inf,-1.,0.,0.,2.,np.inf]])
    fixture = dict(edges=edges,active=edges[:,:-1]<edges[:,1:],calibration_alpha=.01)
    valid = np.ones_like(p,dtype=bool)
    valid[2] = False
    observed = bin_hits(fixture,p[None],h[None],valid[None])[0]
    for b,(lo,hi) in enumerate(zip(edges[0,:-1],edges[0,1:])):
        expected = [ok and any(lo <= t < hi and not prior > t and peak > t
                              for t in range(-3,5)) for prior,peak,ok in zip(p,h,valid)]
        np.testing.assert_array_equal(observed[b], expected)
    # For a single unbounded bin, the strict lower-cut identity is exact.
    one = dict(edges=np.array([[0.,np.inf]]))
    np.testing.assert_array_equal(bin_hits(one,p[None],h[None])[0,0],h>np.maximum(p,0))
    np.testing.assert_array_equal(observed.any(0), valid & (h > p))

    # Disjoint intervals: the original casewise oracle would grant all
    # successes, but no single threshold can succeed on both halves.
    e = np.array([[0.,1.,np.inf],[0.,1.,np.inf]])
    cuts = dict(edges=e,active=e[:,:-1]<e[:,1:],calibration_alpha=.01)
    prev = np.broadcast_to(np.repeat([-1.,1.],50),(2,2,100))
    peak = np.broadcast_to(np.repeat([1.,2.],50),(2,2,100))
    nominee = np.ones((2,100),bool)
    out = audit(cuts,prev,peak,nominee)
    assert out["passes"] and out["wins"].shape == (2,2,2)
    assert np.all(out["wins"]==50) and np.all(out["rival_hits"]==50) and not out["losses"].any()
    assert out["law_lower"].shape == (2,) and out["min_lower"] > .1
    single = audit(cuts,prev[:,0],peak[:,0],nominee[0])
    np.testing.assert_allclose(single["lower"],out["lower"][:,:,0])
    assert not audit(cuts,prev,peak,nominee,margin=out["min_lower"])["passes"]
    nominee[1] = False
    assert not audit(cuts,prev,peak,nominee)["passes"]
    all_win = audit(cuts,prev,peak,np.ones_like(nominee),valid=np.zeros_like(prev,bool))
    np.testing.assert_allclose(all_win["min_lower"],2*.02**.01-1,atol=1e-13)
    # Complementary check of every exact lower limit for a small n.
    vals = _lower(np.arange(13),12,.02)
    assert vals[0] == 0
    for k in range(1,13):
        p0 = vals[k]
        sf = fsum(comb(12,i)*p0**i*(1-p0)**(12-i) for i in range(k,13))
        assert abs(sf-.02)<1e-12
    raises(lambda: calibrate(np.array([[[np.nan]]])))
    raises(lambda: bin_hits(cuts,prev,peak,valid=np.ones(1)))
    raises(lambda: audit(cuts,prev,peak,np.full_like(nominee,2,dtype=float)))
    raises(lambda: audit(cuts,prev,peak,nominee,alpha=.01))
    print("PASS: simultaneous clean ranks, missing ranks, ties, early calls, invalid cases,"
          " bin intersections, independent binomial tails and all-rival/all-law conjunction.")


if __name__ == "__main__":
    self_test()
