"""Closed-form qualification. No calls to the inverse, proposal or table code."""
from fractions import Fraction as F
from functools import lru_cache
from intervals import I, S, exp, M, cos, sin
from route import plan

GAIN=I('.1335147195')
RAD=I('.4')


def factors(row):
    e,k,q,h,b,c = (I(row[n]) for n in
                  ('ex','carrier','slow','third','carrier_field','slow_field'))
    f=(1-e*e).sqrt()
    if row['group']=='Q':
        assert F(row['carrier'])*2==F(row['slow'])+F(row['third'])
        t=c*((k+q)/(k+h))**2*M(k+q)/M(k+h)
    else:
        t=c*I(row['ratio'])
    return e,f,k,q,h,row['sign']*b,c,t


@lru_cache(maxsize=64)
def rays(items,x):
    row=dict(items)
    e,f,k,q,h,a,b,c=factors(row)
    u,v=x*e,-x*f
    if row['group']=='Q':
        carrier3=sin((k-h)*u)
        slow3=cos((q-h)*u)
    else:
        carrier3=sin(k*u)*cos(h*v)
        slow3=cos(q*u)*cos(h*v)
    full=[(2*k,-5*a*a),(2*q,-5*b*b),(2*h,-5*c*c),
          (k+q,-10*a*b*sin((k-q)*u)),(k+h,-10*a*c*carrier3),(q+h,-10*b*c*slow3)]
    return [(r,GAIN*r*r*M(r)*coef) for r,coef in full]


def absolute_shift(row,x,z):
    base=z*z-RAD*RAD
    slab=-1200*GAIN*(z*z+RAD*RAD/4)/(base**3*base.sqrt())
    return slab+sum(g*exp(-r*(z-4)) for r,g in rays(tuple(sorted(row.items())),x))


def odd_energy(row):
    # Exact coefficients for the two odd cross products in the full energy.
    # Vertical and lateral contributions cancel the sum-frequency harmonic
    # for collinear waves. The transverse wave has no lateral dot product.
    e,f,k,q,h,a,b,c=factors(row)
    u,v=4*e,-4*f
    slow=-20*a*b*sin((k-q)*u)
    fast=-20*a*c*(sin((k-h)*u) if row['group']=='Q' else sin(k*u)*cos(h*v))
    assert k+q<k+h
    return ((k+q,slow),(k+h,fast))


def difference(row,z):
    return GAIN*sum(g*r*r*M(r)*exp(-r*(z-4)) for r,g in odd_energy(row))


def check_truth(row):
    # Bound the continuous maximum from energy, without using any measured frequency.
    contrast=odd_energy(row)
    support=all(r.l>=8*S//10 and r.h<=24*S//10 for r,c in contrast)
    registered=[(r,c*M(r)*exp(r/2)) for r,c in contrast]
    tv=sum(r*r*abs(c) for r,c in registered)
    tvbox=sum(r*r*abs(c)*M(r,I('.404'))*exp(r*I('.505')) for r,c in contrast)
    nominal=difference(row,I(4))
    if row['group']=='Q':
        # Exact analytic identity follows from the collinear coefficient ratio.
        assert abs(nominal)<I('1e-32')
        image='identical-plane-pair'
    else:
        assert nominal>0 or nominal<0
        image='nonzero-mirror-at-4A'
    # d in [0,1.2]. Grid of 0.0005 A. A secant over one complete
    # cell bounds the maximum up to TV*step^2/8, even at a cutpoint.
    scale=2000
    end=2400
    points=[I(0) for _ in range(end+1)]
    for r,c in registered:
        step=exp(-r/scale)
        right=exp(-r*I('1.2'))
        value=I(1)
        for i in range(end+1):
            points[i]+=c*(1+(right-1)*i/end-value)
            value=value*step
    assert abs(points[0])<I('1e-32') and abs(points[end])<I('1e-32')
    debit=tv/(8*scale*scale)
    peak=max(p.l for p in points)
    upper=[max(p.h,q.h)+debit.h for p,q in zip(points,points[1:])]
    mask=[i for i,h in enumerate(upper) if h>=peak]
    envelope=[3.5+min(mask)/scale,3.5+(max(mask)+1)/scale]
    regions={'near':(0,720),'middle':(720,1500),'far':(1500,end)}
    margins={}
    for name,(a,b) in regions.items():
        inside=max(p.l for p in points[a+1:b])
        outside=max([points[0].h,points[-1].h]+upper[:a]+upper[b:])
        margins[name]=inside-outside
    valid=[k for k,v in margins.items() if v>S//1000]
    assert len(valid)<=1
    label=valid[0] if valid else 'ambiguous'
    return dict(truth=label,all_maximizers_enclosed_A=envelope,
                band_gap_lower_ueV={k:(I.box(v,v)*1000).as_str(6)[0] for k,v in margins.items()},
                rates_Ainv=[r.as_str(12) for r,_ in contrast],
                registered_TV_upper=tv.as_str(10)[1],max_common_box_TV_upper=tvbox.as_str(10)[1],
                in_class=bool(support and tv<I('115.532') and tvbox<I('115.532')),
                secant_debit_ueV_le=(debit*1000).as_str(8)[1],
                plane=image,nominal_4A_pair_Hz=nominal.as_str(12))


def qualify(packet,row):
    trace=packet['raw']
    errors={}
    pairs={}
    for visit,report in zip(plan(packet['arm']),trace[1:],strict=True):
        if visit['kind'].endswith('terminal'):
            x=int(F(visit['xyz'][0]))
            z=visit['xyz'][2]
            drive=I(F.from_float(report['frequency_shift_hz']))
            errors[visit['i']]=abs(drive-absolute_shift(row,x,I(z)))
            if x:
                pairs.setdefault(z,{})[x]=drive
    paired={}
    for z,pair in pairs.items():
        ideal=difference(row,I(z))
        assert abs(absolute_shift(row,4,I(z))-absolute_shift(row,-4,I(z))-ideal)<I('1e-32')
        paired[z]=abs(pair[4]-pair[-4]-ideal)
    m=max(errors.values(),key=lambda v:v.h)
    p=max(paired.values(),key=lambda v:v.h)
    return dict(terminal_error_Hz_le={str(i):v.as_str(14)[1] for i,v in errors.items()},
                pair_error_Hz_le={z:v.as_str(14)[1] for z,v in paired.items()},
                max_single_Hz_le=m.as_str(14)[1],max_pair_Hz_le=p.as_str(14)[1],
                receiver_ok=m<I('.0005') and p<I('.001'))
