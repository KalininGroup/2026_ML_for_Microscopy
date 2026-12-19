"""Offline identification interval for the declared manufactured constant-energy model only."""
import itertools,re
from fractions import Fraction as F


S=F('224.230435')
U=F(400)
A=F('656.94')
L=1610-A
Z0=F('337.7')
ZLO=Z0-5
ZHI=Z0+5
R=F('.035')
ALPHA=F('.004')
K=F('.001')
SLOTS=(('.85','1'),('1','1'),('1','1.88'),('1.16','1'))
SCREEN=F('28.672')
class Refusal(ValueError):pass
def need(ok,msg):
    if not ok:raise Refusal(msg)
def f(x):
    need(isinstance(x,(str,float,int,F)) and not isinstance(x,bool),'Expected a finite scalar.')
    literal=str(x)
    need(len(literal)<=96 and re.fullmatch(r'[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]{1,2})?|[0-9]+/[0-9]+)',literal),
         'Expected a bounded decimal or integer fraction.')
    try:v=F(str(x))
    except (ValueError,OverflowError,ZeroDivisionError):
        raise Refusal('Nonfinite or malformed input.') from None
    need(abs(v)<10**8,'Input outside the supported scale.')
    return v
def bounds(x,r):
    x=f(x);r=f(r)
    need(r>=0,'Bounds must be nonnegative and include calibration and model error.')
    return x-r,x+r
def mm(X,Y):
    a,b,c,d=X;e,u,v,w=Y
    return a*e+b*v,a*u+b*w,c*e+d*v,c*u+d*w
def drift(x):return F(1),F(x),F(0),F(1)
def lens(i,w):return F(1),F(0),-F(i)**2/w,F(1)
def transfer(slot):
    i,j=SLOTS[slot-1]
    c1=F('537.8');c2=F('634.5')
    mat=drift(c1-S)
    for m in [lens(i,2000),drift(c2-c1),lens(j,1500),drift(A-c2)]:mat=mm(m,mat)
    a,b,c,d=mat;need(a*d-b*c==1 and b>0,'Unsupported transfer')
    return a,b,c,d
def vertices(constraints):
    # Each inequality is a*q + b*g <= c. The positive gain box bounds the polytope.
    solutions=set()
    for (a,b,c),(d,e,h) in itertools.combinations(constraints,2):
        det=a*e-b*d
        if det==0:continue
        q=(c*e-b*h)/det;g=(a*h-c*d)/det
        if all(i*q+j*g<=k for i,j,k in constraints):solutions.add((q,g))
    need(solutions,'No admissible world. Check support, calibration, uncertainty bounds and transfer assumptions.')
    return solutions
def guard(config):
    need(config.get('model')=='manufactured-linear-v1','This check is specific to the manufactured linear model.')
    need(config.get('assumptions_verified') is True,'No model-based decision without an independent assumption check.')
    gl,gh=map(f,config['gain_bounds'])
    need(F('.75')<=gl<=gh<=F('1.25'),'Relative gain must have independently supported bounds in [.75,1.25].')
    z=f(config['estimate_mm'])
    need(ZLO<=z<=ZHI,'Requested estimate outside the stated prior support.')
    C=[(F(0),-F(1),-gl),(F(0),F(1),gh),(-F(1),ZLO-S,F(0)),(F(1),S-ZHI,F(0))]
    seen=set();q_intervals=[]
    need(isinstance(config['views'],list) and 1<=len(config['views'])<=4,'Need one to four distinct usable views.')
    for v in config['views']:
        slot=v['slot']
        need(type(slot) is int and 1<=slot<=4 and slot not in seen,'Invalid or duplicate slot.')
        seen.add(slot)
        need(v['supported'] is True,'Unsupported or clipped view. Do not treat it as a zero.')
        a,b,c,d=transfer(slot)
        x0,x1=bounds(v['x_um'],v['bound_um'])
        y0,y1=bounds(v['y_um'],v['bound_um'])
        need(y0<=0<=y1,'Transverse centroid contradicts the fixed direction.')
        r0,r1=bounds(v['rms_um'],v['rms_bound_um'])
        r2=(1000*R*(1+L*d/b))**2/2
        need(f(v['rms_um'])>0 and max(F(0),r0)**2<=r2<=r1**2,'RMS spot size contradicts the model.')
        i0,i1=bounds(v['fraction'],v['fraction_bound'])
        need(0<f(v['fraction'])<=1 and i0<=(R/(b*ALPHA))**2<=i1,'Aperture throughput contradicts the model.')
        scale=1000*L*K/b
        q0,q1=x0/scale,x1/scale
        C.extend([(F(1),F(0),q1),(-F(1),F(0),-q0)])
        q_intervals.append((q0,q1))
        # Require the whole pullback disk in the angular source for both kick and no kick.
        need(R<=b*ALPHA,'Unkicked beam outside the full-support region.')
        C.extend([(K*a,-K*b,b*ALPHA-R),(-K*a,K*b,b*ALPHA-R)])
        # A conservative interior condition for a square detector, positive axial q.
        C.append((L*K/b,F(0),SCREEN-abs(1+L*d/b)*R))
    monitor=config.get('monitor')
    if monitor is not None:
        need(monitor.get('kind')=='registered_preselection','Monitor must see the beam before aperture selection.')
        t0,t1=bounds(monitor['difference_um'],monitor['bound_um'])
        t0/=1000*K;t1/=1000*K
        C.extend([(-F(1),U-S,t1),(F(1),S-U,-t0)])
    points=vertices(C)
    candidates=sorted((S+q/g,g,q) for q,g in points)
    lo,hi=candidates[0][0],candidates[-1][0]
    e=max(z-lo,hi-z);rad=(hi-lo)/2
    return dict(scope='manufactured optics only',slots=sorted(seen),
        feasible_height_mm=[float(lo),float(hi)],minimax_midpoint_mm=float((lo+hi)/2),
        minimax_radius_mm=float(rad),submitted_estimate_mm=float(z),worst_error_mm=float(e),
        tolerance=[dict(mm=float(t),chosen_estimate_supported=bool(e<=t),some_estimate_supported=bool(rad<=t))
                   for t in (F('.2'),F(2),F(5))],
        compatible_over_5mm=bool(e>5),support_count=len(seen),rank_height_and_gain=2 if monitor else 1,
        endpoints=[dict(z_mm=float(a),gain=float(g),q_mm=float(q)) for a,g,q in (candidates[0],candidates[-1])])
