"""All-measure work-band lower bounds. No generator, API, response templates or truth inputs."""
from pathlib import Path
import json
from fractions import Fraction as F
from intervals import I, S, exp, M
from settings import HEIGHTS, XS, TV, KAPPA, EPS, VERTICES, BANDS, OUTSIDE, L

BASE=Path(__file__).resolve().parent
U=10**12
RATES=tuple(F(i,200)for i in range(160,481))
MIN_GAIN=F('.001')  # meV
TOL=F('.005')
WMAX=F('1.022')
R2=F(2)
PARAM=L**2/4*(12*F('.004')**2+6*F('.005')**2)/8
DEPTH=WMAX*TOL**2/8

def packed(a):
    # Approximate every scalar by an integer / U with absolute error <= 2/U.
    q=(a.l*U)//S
    assert (q+2)*S>=a.h*U and abs(q)<=2*U
    return q

def matrix():
    assert exp(I('.009')*I('2.4')) < WMAX
    assert (F('.81')+L)**2*WMAX*L**2/4+WMAX*L**2/4*(F('.4')**2+F('.404')**2)<R2
    assert 2*F('2.4')**2*WMAX < 12 and F('2.4')**2*WMAX < 6
    K={d:[]for d in set(x for depths in OUTSIDE.values() for x in depths)|set(BANDS.values())}
    E={t:[]for xs in XS.values()for t in xs}
    W={vertex:[]for vertex in VERTICES}
    for r in RATES:
        v=I(r)
        e=exp(-v/200)
        allp=[I(1)]
        for _ in range(240):
            allp.append(e*allp[-1])
        for d,arr in K.items():
            q=allp[int(200*d)] if (200*d).denominator==1 else exp(-v*d)
            arr.append((1+(allp[-1]-1)*d/L-q)/v**2)
        for t in E:
            E[t].append(packed(exp(-v*t)))
        for (a,z),arr in W.items():
            arr.append(packed(exp(v*z)*M(v)/M(v,I(a))))
    kernels={}
    for band,t in BANDS.items():
        for d in OUTSIDE[band]:
            kernels[band,d]=[packed(x-y)for x,y in zip(K[t],K[d])]
    return kernels,E,W

def sequence():
    for band in BANDS:
        for vertex in VERTICES:
            for depth in OUTSIDE[band]:
                yield band,vertex,depth

def weights(key):
    cc=json.loads((BASE/f'weights-{key}.json').read_text())
    assert len(cc)==len(list(sequence()))
    assert all(len(row)==len(XS[key]) and sum(map(abs,row))<U and
               all(type(x)==int for x in row) for row in cc)
    return cc

def ceiling(x):
    return -((-x.numerator)//x.denominator)

def certify(key,common):
    kernels,expansions,W=common
    meters=list(zip(*(expansions[t]for t in XS[key]),strict=True))
    losses=[]
    for (band,vertex,d),c in zip(sequence(),weights(key),strict=True):
        # Packed |Kdiff*W - c.E| on each knot. Kdiff and W errors cost
        # <= 2/U*(1.022+2), E costs <= 2/U, absorbed by 10/U.
        worst=max(abs(k*w-sum(a*b for a,b in zip(c,v)))
                    for k,w,v in zip(kernels[band,d],W[vertex],meters,strict=True))
        norm=F(sum(map(abs,c)),U)
        rate=(R2+norm*L**2)*TOL**2/8
        R=F(worst,U**2)+F(10,U)+rate+PARAM+DEPTH
        total=TV*R+EPS*norm/KAPPA
        losses.append(ceiling(total*U))
    return losses

def load_loss(key):
    return json.loads((BASE/f'penalty-{key}.json').read_text())

def score(key, y):
    """One Hz difference per retained depth, sorted ascending. Both bands checked."""
    assert len(y)==len(XS[key]) and all(isinstance(t,F) for t in y)
    loss=load_loss(key)
    low={b:None for b in BANDS}
    for (b,(a,z),d),c,q in zip(sequence(),weights(key),loss,strict=True):
        witness=(sum(f*t for f,t in zip(c,y,strict=True))/KAPPA-q)/U
        if low[b] is None or witness<low[b]:
            low[b]=witness
    winner=[b for b in BANDS if low[b]>MIN_GAIN]
    # Fail closed if contradictory or absent.
    return dict(guaranteed_lower_ueV={b:I(val*1000).as_str(6)[0]for b,val in low.items()},
                proposal=winner[0]if len(winner)==1 else 'WITHHOLD')

if __name__=='__main__':
    import sys
    common=matrix()
    for key in HEIGHTS:
        proof=certify(key,common)
        if sys.argv[1:]==['--create']:
            with (BASE/f'penalty-{key}.json').open('x')as f:
                json.dump(proof,f,separators=(',',':'))
        assert proof==load_loss(key)
        print(key,len(proof),'rigorous penalty rows')
