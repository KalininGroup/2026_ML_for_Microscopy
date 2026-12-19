"""Independent numerical audit using direct 3D gradients and a force-orbit quadrature.
Reads only the stored geometry and ordinary output. No project module is imported.
"""
from fractions import Fraction as F
from pathlib import Path
from math import pi,exp,sin,cos,sqrt,fsum
import sys,json

if not __debug__:
    raise RuntimeError('Requires assertions.')
here=Path(__file__).resolve().parent
records=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else here/'records'
def load(p):
    return json.loads((records/p).read_bytes())

N=128
theta=[pi*(i+.5)/N for i in range(N)]
abscissa=[.4*cos(t) for t in theta]
quad=[2*sin(t)**2/N for t in theta]

def profile(row,x,y=0.):
    val=lambda t:float(F(row[t]))
    alpha=val('ex')
    beta=sqrt(1-alpha**2)
    long=alpha*x+beta*y
    across=alpha*y-beta*x
    p=val('carrier')
    q=val('slow')
    h=val('third')
    third=val('slow_field')
    if row['group']=='Q':
        moment=lambda r:fsum(w*exp(-r*u) for w,u in zip(quad,abscissa))
        third*=(p+q)**2*moment(p+q)/((p+h)**2*moment(p+h))
        channel=long
    else:
        third*=val('ratio')
        channel=across
    # Explicit derivatives in the orthonormal longitudinal, transverse, z frame.
    b=val('carrier_field')*row['sign']
    c=val('slow_field')
    terms=[(p,b*cos(p*long),0.,-b*sin(p*long)),
           (q,-c*sin(q*long),0.,-c*cos(q*long))]
    sine=-third*sin(h*channel)
    last=(sine,0.) if row['group']=='Q' else (0.,sine)
    terms.append((h,*last,-third*cos(h*channel)))
    def uf(z):
        a=b=c=d=e=f=0.
        for rate,du,dv,dw in terms:
            t=exp(-rate*(z-4))
            a+=t*du
            b+=t*dv
            c+=t*dw
            d-=t*rate*du
            e-=t*rate*dv
            f-=t*rate*dw
        u=-100/z**3-5*(a*a+b*b+c*c)
        force=-300/z**4+10*(a*d+b*e+c*f)
        return u,force
    def fm(z):
        return -2*.1335147195/.4*fsum(cos(t)*uf(z+w)[1] for t,w in zip(theta,abscissa))/N
    def energy(z):
        return fsum(v*uf(z+w)[0] for w,v in zip(abscissa,quad))
    return fm,energy


def main():
    sources=load('roster.json')
    truths=load('truth.json')
    results=load('result.json')['rows']
    worst=0.
    for slot,row in sources.items():
        terms={x:profile(row,x) for x in (-4,0,4)}
        fm=lambda x,z:terms[x][0](z)
        gap=fm(4,4)-fm(-4,4)
        lo,hi=map(float,truths[slot]['nominal_4A_pair_Hz'])
        assert lo-1e-11<=gap<=hi+1e-11
        for arm in ('two','five'):
            key=slot+'-'+arm
            if results[key]['outcome']=='procedure_failure':
                continue
            raw=load(key+'/raw.json')['raw']
            values=[]
            for r in raw:
                if r['dwell_s']!=.08:
                    continue
                d=abs(r['frequency_shift_hz']-fm(r['command_x_a'],r['command_z_a']))
                values.append(d)
            assert len(values)=={'two':6,'five':12}[arm]
            assert abs(max(values)-float(results[key]['receiver']['max_single_Hz_le']))<1e-12
            worst=max(worst,max(values))
        # The direct energy check evaluates the entire surface energy at both sites,
        # then subtracts and forms the chord. No two-mode reduction.
        u=[terms[4][1](3.5+i/400)-terms[-4][1](3.5+i/400) for i in range(481)]
        work=[u[0]+(u[-1]-u[0])*i/480-t for i,t in enumerate(u)]
        z=3.5+work.index(max(work))/400
        lo,hi=truths[slot]['all_maximizers_enclosed_A']
        assert lo-.0025<=z<=hi+.0025
        print(slot,'4 A difference Hz',round(gap,9),'direct energy grid maximum A',round(z,4))
    print('Largest absolute terminal difference from the force integral, Hz',worst)


if __name__=='__main__':
    main()
