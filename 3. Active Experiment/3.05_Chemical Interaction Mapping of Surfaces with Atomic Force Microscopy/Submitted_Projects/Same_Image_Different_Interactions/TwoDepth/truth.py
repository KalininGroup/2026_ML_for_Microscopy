"""Independent interval receiver validation and synthetic ground truth. No input to inference."""
from functools import lru_cache
from fractions import Fraction as F
from intervals import I, PI, S, cos, sin, M, exp

A = I('.40')
K = I('.80')
JS = I('.20'), I('.35')
CHI = I('.1335147195')
FORCE = I('1.602176634')
LAMBDA = I(10)
C0 = I(100)
RHO = FORCE*PI*A/(2*CHI)
def terms():
    for j in JS:
        r, t = 2*K-j, 2*K+j
        c = -2*LAMBDA*K*(K-j)*sin(j*4)
        ratio = (r/t)**2*M(r)/M(t)
        yield r, c
        yield t, -c*ratio


T = tuple(terms())
assert min(q.l for q,c in T if c > 0) > max(q.h for q,c in T if c < 0)
assert sum(c > 0 for q,c in T)==sum(c < 0 for q,c in T)==2


def fm(z):
    return CHI*sum(c*r**2*M(r)*exp(-r*(z-4)) for r,c in T)


@lru_cache(maxsize=None)
def full_modes(x, orientation):
    v = [(K, I(orientation), -PI/2)]
    for j in JS:
        a, b, r, q = K-j,K+j,2*K-j,2*K+j
        v.append((a,I(1),I(0)))
        v.append((b,a/b*(r/q)**2*M(r)/M(q), I(0)))
    out = []
    for a,u,p in v:
        for b,w,q in v:
            r = a+b
            f = -CHI*LAMBDA/2*u*w*a*b*cos((a-b)*x+p-q)
            out.append((r, f*r**2*M(r)))
    return tuple(out)


def channel(x,z,orientation=1):
    # S_A[z^-5] = (z^2+A^2/4)/(z^2-A^2)^(7/2)
    b = z*z - A*A
    slab = -12*C0*CHI*(z*z+A*A/4)/(b**3*b.sqrt())
    return slab+sum(c*exp(-r*(z-4)) for r,c in full_modes(x,orientation))



def audit_orientation(sigma):
    """Independent witness comparison in the full four-rate solution."""
    # The odd curvature is a slow negative group and a fast positive group.
    # Its fast/slow ratio strictly decreases with height and equals one at d=.5.
    # Hence Q is concave then convex for +1, and the reverse for -1.
    assert sigma in (-1,1)
    weights=[(r,c*M(r)*exp(r/2))for r,c in T]
    tv=sum(abs(c)*r**2 for r,c in weights)
    assert tv < '115.532'
    L=I('1.2')
    def gap(d):
        x=I(d)
        return sigma*sum(c*(1+x*(exp(-r*L)-1)/L-exp(-r*x))for r,c in weights)
    def slope(d):
        x=I(d)
        return sigma*sum(c*((exp(-r*L)-1)/L+r*exp(-r*x))for r,c in weights)
    if sigma==1:
        label,cut,w='near','.36','.217'
        assert slope(cut)<0
    else:
        label,cut,w='far','.75','.9075'
        assert slope(cut)>0
    lower=gap(w)-max([I(0),gap(cut)],key=lambda t:t.h)
    assert lower>I('.001')
    return dict(orientation=sigma,correct_band=label,actual_TV_upper=tv.as_str(8)[1],
                direct_nominal_margin_ueV_ge=(lower*1000).as_str(6)[0])

def qualify(trace,plan,sigma):
    """Only after frozen ordinary predictions. No offset corrections returned."""
    rows=[]
    diff={}
    for p,record in zip(plan,trace[1:],strict=True):
        if not p['kind'].endswith('terminal'):
            continue
        x=int(F(p['xyz'][0]))
        z=I(p['xyz'][2])
        drive=I(F.from_float(record['frequency_shift_hz']))
        delta=drive-channel(x,z,sigma)
        rows.append((p['i'],abs(delta)))
        if x:
            diff.setdefault(p['xyz'][2],{})[x]=drive
    residuals=[]
    for z,q in diff.items():
        residuals.append(abs(q[4]-q[-4]-sigma*fm(I(z))))
        assert abs(channel(4,I(z),sigma)-channel(-4,I(z),sigma)-sigma*fm(I(z)))<I('1e-32')
    return dict(pass_receiver=all(v<I('.0005')for _,v in rows) and all(v<I('.001')for v in residuals),
                terminal_abs_error_Hz_le={str(k):v.as_str(12)[1]for k,v in rows},
                max_terminal_abs_error_Hz_le=max((v for _,v in rows),key=lambda t:t.h).as_str(14)[1],
                max_pair_abs_error_Hz_le=max(residuals,key=lambda t:t.h).as_str(14)[1])
