"""Prospective paired-price gate illustrated with saved aggregates.

The price analysis is exploratory. Results in this file cannot turn a
retrospective comparator choice into a preregistered claim. No simulation.
"""
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy_cost import ALTERNATIVE, CAP, CYCLE, emit, load, require


def mean_lower(paired, bound, alpha=.05):
    """One-sided lower confidence bound if independent identical draws, X>=-bound.

    P(geomean(bound+X)>=(bound+E X)*alpha^(-1/n)) <= alpha by Markov
    applied to the nonnegative product. Zero product returns the trivial bound.
    """
    require(len(paired)>0 and 0<alpha<1 and math.isfinite(bound) and bound>0
            and all(math.isfinite(x) and x>=-bound for x in paired),"Invalid gain range")
    if min(paired)==-bound:return -float(bound)
    return bound*math.expm1((math.fsum(math.log1p(x/bound) for x in paired)+math.log(alpha))/len(paired))


def illustration(r,cooldown,alpha=.05):
    """One replacement at fixed cost, complete releases and independent pairs."""
    cost=CYCLE+cooldown
    early_e=r["bad"][ALTERNATIVE]
    early_h=r["bad"]["HF"]
    gain=r["gap"]
    require(cooldown>=0 and len(gain)==len(early_e)==len(early_h),"Bad price")
    # The second bound needs this relation on the whole population, not just
    # in the observed rows. Missing launches can invalidate that relation.
    require(all(x<=y or d>0 for d,x,y in zip(gain,early_e,early_h)),"Non-monotone early indicator")
    x=[d-cost*(e-h) for d,e,h in zip(gain,early_e,early_h)]
    return dict(cooldown_s=cooldown, extra_s=cost, paired_mean_s=math.fsum(x)/len(x),
                illustrative_lower_generic_s=mean_lower(x,CAP+cost,alpha),
                illustrative_lower_if_monotone_s=mean_lower(x,max(CAP,cost),alpha))


def exact_zero_events_n(risk_limit,alpha=.05):
    """Smallest iid sample size to clear a strict one-sided risk target with zero events."""
    require(0<risk_limit<1 and 0<alpha<1,"Invalid risk settings")
    n=math.floor(math.log(alpha)/math.log1p(-risk_limit))+1
    while 1-alpha**(1/n)>=risk_limit:n+=1
    return n


if __name__=="__main__":
    archived=load()
    emit([illustration(archived,c) for c in (0,186,300,414,512,900,1800,3600,7866)])
