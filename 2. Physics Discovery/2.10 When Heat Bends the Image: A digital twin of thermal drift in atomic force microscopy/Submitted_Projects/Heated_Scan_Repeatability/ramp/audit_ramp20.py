"""Optional one-record audit after a commissioning alarm. No fitting or LP.

Replay the supplied finite prefix as exact rational arithmetic on the stored
binary64 readings, weights and certified support tables. No tolerance is
used to excuse a nonpositive contradiction. This does not certify rounding
inside the original model tables. It has no role in selecting a controller,
producing the first alarm, or a timed decision. Run outside the fast path.
"""
from fractions import Fraction as F
from math import isfinite
import ramp20 as R


def _q(x):
    return F.from_float(float(x))


def audit(g, readings, error_K=.001, kind="signed"):
    """Pass only the single record's rows through its reported alarm tick.

    A positive result proves inconsistency by this prefix, not minimal time.
    Missing/corrupt observations are refusals rather than physical witnesses.
    """
    if kind not in ("point","common","signed") or not 1<=len(readings)<=20:
        raise ValueError("Require a named test and 1..20 complete observations")
    if any(len(row)!=4 for row in readings) or not isfinite(error_K) or error_K<0:
        raise ValueError("Invalid input dimensions or readout error")
    y = [_q(v) for row in readings for v in row]
    eps = _q(error_K)+_q(R.PAD)
    for i,x in enumerate(y):
        hi = x-_q(g.point_hi[i])-eps
        lo = _q(g.point_lo[i])-x-eps
        if max(lo,hi)>0:
            return dict(certified=True,method="point",tick=1+i//4,
                        channel=R.IDS[i%4],direction="low" if lo>hi else "high",
                        margin_K=float(max(lo,hi)))
    if kind=="point":
        return dict(certified=False)
    checks = [(g.common, i, x, eps, ("raw",i//4+1,i%4))
              for i,x in enumerate(y)]
    if kind=="signed" and g.signed is not None:
        count=g.signed.count
        for i,row in enumerate(g.W[:len(readings)*count]):
            last=(i//count+1)*4
            if any(row[last:]):
                raise ValueError("Future weight in supplied contrast")
            w=list(map(_q,row[:last]))
            x=sum(a*b for a,b in zip(w,y))
            noise=_q(R.PAD)+_q(error_K)*max(1,sum(map(abs,w)))
            checks.append((g.signed,i,x,noise,("contrast",i//count+1,i%count)))

    def reject_cell(j):
        # Each line is a*theta >= b. A single violated line on [0,1]
        # suffices. Otherwise retain only the two strongest opposing lines.
        lower=upper=None
        for table,i,x,e,tag in checks:
            left=_q(table.lo[j,i])-x-e
            right=x-_q(table.hi[j,i])-e
            if max(left,right)>0:
                return (max(left,right),tag,"outer-low" if left>right else "outer-high")
            for a,b,side in [
                    (_q(table.sh[j,i]),x-e-_q(table.base_hi[j,i]),"high"),
                    (-_q(table.sl[j,i]),_q(table.base_lo[j,i])-x-e,"low")]:
                if min(b,b-a)>0:
                    return (min(b,b-a),tag,side)
                if a>0 and (lower is None or b/a>lower[0]):
                    lower=(b/a,a,b,tag,side)
                if a<0 and (upper is None or b/a<upper[0]):
                    upper=(b/a,a,b,tag,side)
        if lower is not None and upper is not None and lower[0]>upper[0]:
            _,a,b,tag1,side1=lower
            _,c,d,tag2,side2=upper
            # Nonnegative weights -c/(a-c), a/(a-c) cancel theta exactly.
            residual=(-c*b+a*d)/(a-c)
            if residual>0:
                return (residual,tag1,side1,tag2,side2)
        return None

    witnesses=[]
    for j in range(len(g.rates)-1):
        answer=reject_cell(j)
        if answer is None:
            return dict(certified=False,unresolved_cell=j)
        witnesses.append(dict(cell=j,margin_K=float(answer[0]),terms=answer[1:]))
    return dict(certified=True,method=kind,through_tick=len(readings),witnesses=witnesses,
                margin_K=min(w["margin_K"] for w in witnesses))
