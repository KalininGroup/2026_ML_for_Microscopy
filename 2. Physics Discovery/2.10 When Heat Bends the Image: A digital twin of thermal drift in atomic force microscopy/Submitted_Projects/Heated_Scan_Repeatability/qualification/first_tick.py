"""Rational coefficient proof for the four corner probes.

Run python3 -IBS first_tick.py. Only exact fractions enter the inequalities.
The source graph is transcribed from heaters15/physics.py. No file reads.
"""
from fractions import Fraction as Q
from math import factorial

N = 10
ORDER = 31
Q0 = 4


LAGS = {0:Q('1.2'), 8:Q('1.9'), 27:Q('2.6'), 35:Q('3.3')}


def graph(contact,node):
    c = [Q('.1035')]*36 + list(map(Q, ['.27','1.77','.655','2.075']))
    s, v = [Q(0)]*40, [Q(0)]*40
    links = [{} for _ in c]
    def link(i,j,g):
        assert j not in links[i]
        links[i][j] = links[j][i] = g
    for i in range(36):
        y,x=divmod(i,9)
        if x<8: link(i,i+1,Q('.049'))
        if y<3: link(i,i+9,Q('.1165'))
        s[i] = Q('.012')*(Q('1.35')-Q('.7')*x/8)*(Q('1.12')-Q('.24')*y/3)
        v[i] = Q('.001') + Q('.0018')*(x in (0,8))
    assert s[0]==Q('.018144') and s[1]==Q('.016968') and s[9]==Q('.016848')
    s[node] *= contact
    for i,plate in [(36,[1,2,10,11,19]), (37,[16,24,25,33,34])]:
        for j in plate: link(i,j,Q('.023')/5)
        link(i,38,Q('.00235'))
        link(i,39,Q('.00155'))
    for j in [4,5,12,13,21,22,30,31]: link(j,39,Q('.0011'))
    link(38,39,Q('.0045'))
    v[38],v[39] = Q('.0022'),Q('.0036')
    P = []
    for i,d in enumerate(links):
        scale = Q0*c[i]
        p = {j:g/scale for j,g in d.items()}
        p[i] = 1-(sum(d.values())+s[i]+v[i])/scale
        assert min(p.values())>=0 and sum(p.values())<=1
        P.append(p)
    return P,[a/b for a,b in zip(s,c)]


def taylor(x,order):
    return sum((-x)**j/factorial(j) for j in range(order+1))


def coefficient(rate,contact,source,node=0):
    """Lower and upper lagged rise in K per K of first ramp increment."""
    assert 0<=contact<=1 and rate>0 and source>0
    P,b = graph(contact,node)
    vmax = max(b)
    x = Q0*rate
    value = mass = Q(0)
    for m in range(N+1):
        # Integral of (1-t)(xt)^m/m! times an odd Taylor lower for exp(-xt).
        w = x**m/factorial(m)*sum((-x)**j/
            (factorial(j)*(m+j+1)*(m+j+2)) for j in range(ORDER+1))
        assert w>=0 and 0<=b[node]<=vmax
        mass += w
        value += w*b[node]
        b = [sum(v*b[j] for j,v in row.items()) for row in P]
    assert 0<mass<Q(1,2)
    lo = 1-taylor(1/LAGS[node],ORDER-1)
    hi = 1-taylor(1/LAGS[node],ORDER)
    assert 0<lo<hi<1
    return (rate*source*lo*value,
            rate*source*hi*(value + (Q(1,2)-mass)*vmax))


def bounds_mK(interval):
    # Outward rounding for a 0.5 K rise during the first second.
    scale=500000
    low,high = interval
    return (low*scale).__floor__()/1000, (high*scale).__ceil__()/1000


if __name__=='__main__':
    l,h=Q('.95'),Q('1.05')
    good=coefficient(l,1,l)
    high=coefficient(h,1,h)
    print("0.5 K first increment, SW latent lagged reading in mK")
    print("supported envelope", bounds_mK((good[0],high[1])))
    print("supported low extremum enclosed by",bounds_mK(good))
    assert Q('.040822') <= good[0] <= high[1] <= Q('.049434')
    for label,r,g in [('SW open',h,0), ('25% SW',h,Q('.25')),
                      ('50% SW',h,Q('.50')), ('65% SW',h,Q('.65')),
                      ('half rate',Q('.50'),1)]:
        case = coefficient(r,g,h)
        gap = 500*(good[0]-case[1])
        print(label, "upper extremum enclosed by",bounds_mK(case),
              "disjoint at e=1,3 mK",gap>2,gap>6)
        if label in ("SW open","25% SW","half rate"):
            assert 500*case[1]+6 < Q("20.411")
        if label=="25% SW":
            assert 470*good[0]-3 >= Q("16.186") > Q("15.995") >= 530*case[1]+3
        if label=="50% SW":
            assert 500*case[1]+2 < Q("20.411")
            assert 500*case[0] >= Q("18.5")-3 and 500*good[1] <= Q("18.5")+3
        if label=="65% SW":
            assert 500*case[0] >= Q("19.7")-1 and 500*good[1] <= Q("19.7")+1
    # Extra 5 mW at node 0 for the whole first second, outside the r scaling.
    loss = h*Q('.186444')
    added = ((1-taylor(Q(5,6),ORDER-1)) * Q('.005')/loss *
             (1-taylor(loss/Q('.1035'),ORDER-1)))
    assert added>Q('.012') and 500*good[0]+1000*added > Q("24.717")+6
    print("extra rise lower bound mK",int(10**6*added)/1000)
    print("Other probes, same 0.5 K increment, outward mK bounds")
    expected = {8:(7505,9137),27:(9576,11651),35:(3960,4842)}
    for i in (8,27,35):
        good = coefficient(l,1,l,i)
        high = coefficient(h,1,h,i)
        low,upper=expected[i]
        assert low <= 500000*good[0] <= 500000*high[1] <= upper
        print(i,"supported",bounds_mK((good[0],high[1])))
        for contact in [0, Q('.25'),Q('.50')]:
            worst = coefficient(h,contact,h,i)
            gap = 500*(good[0]-worst[1])
            if contact==0 or (contact==Q('.25') and i!=35):
                assert 500000*worst[1]+2000 < low
            print(i,"contact",contact,"upper extremum",bounds_mK(worst),"e=1,3",gap>2,gap>6)
