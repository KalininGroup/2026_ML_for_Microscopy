"""Post-acquisition numerical cross-check. Standard library only.
No project modules are imported. This check cannot change a recorded decision.
The interval replay in replay.py, not this floating check, supplies the proof.
"""
import sys
import json
from math import exp, expm1, log, sin, cos, pi, fsum
from pathlib import Path
from functools import cache

if not __debug__ or sys.version_info < (3,11):
    raise RuntimeError('Use Python 3.11 or higher with assertions.')
here = Path(__file__).resolve().parent
records = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else here/'records'
gain = .1335147195
L = 1.2
arms = {'two': (3.7473288486,4.1000000000),
        'five': (3.529366090223,3.747328848625,4.1,4.452671151375,4.670633909777)}
orientation = {'A':-1,'B':1}


def read(f):
    return json.loads(f.read_text(encoding='utf-8'))


# Integrate the force on the actual cosine orbit. No intensity products,
# vertical curvature table, closed slab integral or Bessel series are used.
N = 256
angles = tuple((i+.5)*pi/N for i in range(N))
cosines = tuple(map(cos, angles))
semicircle = tuple(2*sin(u)**2/N for u in angles)


@cache
def aperture(r, a=.4):
    return fsum(w*exp(-a*r*c) for w,c in zip(semicircle,cosines))


def independent_shift(x,z,sign):
    modes = [(.8,sign,-pi/2)]
    for split in (.2,.35):
        p,q = .8-split,.8+split
        u,v = 1.6-split,1.6+split
        modes.extend(((p,1.,0.),(q,p/q*(u/v)**2*aperture(u)/aperture(v),0.)))
    amplitudes = [(k,k*b*sin(k*x+t),k*b*cos(k*x+t)) for k,b,t in modes]

    def force(h):
        sx = sz = rx = rz = 0.
        for k,v,w in amplitudes:
            t = exp(-k*(h-4.))
            sx += t*v
            sz += t*w
            rx += k*t*v
            rz += k*t*w
        return -300/h**4 - 10*(sx*rx+sz*rz)

    return -2*gain/(.4*N)*fsum(c*force(z+.4*c) for c in cosines)


def commands(arm):
    # Independent construction. The two parked lateral jumps and the
    # HOME return all take place at 4.7 A. The reset is included here.
    yield 0,4.7,0
    for ticks in (19200,2400,3000):
        yield 0,4.7,ticks
    for x in (+4,-4):
        yield x,4.7,3000
        for z in reversed(arms[arm]):
            yield x,z,19200
            yield x,z,2400
        yield x,4.7,11700
        yield x,4.7,3000
    for ticks in (3000,19200,2400):
        yield 0,4.7,ticks


def extract(key):
    slot,arm = key.split('-')
    raw = read(records/key/'raw.json')['raw']
    reports = {}
    simulation = 0
    stage,oldx = 4.7,0
    max_abs,pose,terminals = 0.,0.,0
    for i,(r,(x,z,t)) in enumerate(zip(raw,commands(arm),strict=True)):
        simulation += t
        assert r['measurement_index']==i and r['dwell_s']==t/30000
        assert abs(r['time_s']-simulation/30000)<1.e-9
        assert (r['command_x_a'],r['command_y_a'],r['command_z_a'])==(x,0,z)
        assert abs(r['phase_error_rad'])<=.32 and .949<=r['amplitude_pm']/40<=1.00001
        if x!=oldx:
            assert z==4.7 and abs(stage-4.7)<.00005
        stage = z+(stage-z)*exp(-t/1140)
        oldx = x
        if t==11700:
            assert abs(stage-4.7)<.00005
        if t==2400:
            assert abs(r['phase_error_rad'])<=.0001 and abs(r['amplitude_pm']-40)<=.001
            pose = max(pose,abs(stage-z))
            f = r['frequency_shift_hz']
            g = independent_shift(x,z,orientation[slot])
            terminals += 1
            max_abs = max(max_abs,abs(f-g))
            if x:
                reports[x,z] = f,g
    assert pose<8e-9 and max_abs<.0005
    assert abs(raw[2]['frequency_shift_hz']-raw[-1]['frequency_shift_hz'])<=.001
    assert (len(raw)-1,simulation)=={'two':(20,171000),'five':(32,300600)}[arm]
    pairs = []
    errors = []
    for z in arms[arm]:
        fp,gp = reports[4,z]
        fm,gm = reports[-4,z]
        pairs.append(fp-fm)
        errors.append(abs((fp-fm)-(gp-gm)))
        assert fp<0 and fm<0
    assert max(errors)<.001
    return dict(freq=pairs,ticks=simulation,paid=len(raw)-1,terminals=terminals,
                worst=max_abs,difference=max(errors),pose=pose)


def singleton_example(data):
    # One pure rate per site gives the same exact two absolute shifts
    # at one chosen height. The test is static and ignores all other reports.
    dstar = -log(-expm1(-L)/L)
    assert .36<dstar<.75
    mx = 0.
    for s in orientation:
        for z,y in zip(arms['two'],data[s+'-two']['freq'],strict=True):
            m = y*exp(z-3.5)/gain
            assert abs(gain*m*exp(-(z-3.5))-y)<1e-14 and 0<abs(m)<7
            mx = max(mx,abs(m))
    print(f'Each selected differential alone admits a one-rate alternative. Max TV {mx:.8f}.')
    print(f'Positive coefficient gives a peak at {3.5+dstar:.9f} A. Negative gives both endpoints.')


# Floating re-evaluation with expm1, direct semicircle quadrature and fsum.
rates = [j/200 for j in range(160,481)]


@cache
def kernel(d):
    return tuple((d*expm1(-r*L)/L-expm1(-r*d))/(r*r) for r in rates)


@cache
def sensitivity(a,offset):
    return tuple(exp(offset*r)*aperture(r)/aperture(r,a) for r in rates)


def regrade(arm,data):
    xs = [z-3.5 for z in arms[arm]]
    matrix = [[exp(-r*x) for x in xs] for r in rates]
    weights = read(here/f'weights-{arm}.json')
    locked = read(here/f'penalty-{arm}.json')
    grid = {'near':(.217,[0.]+[i/200 for i in range(72,241)]),
            'far':(.9075,[i/200 for i in range(151)]+[1.2])}
    low = {s:{b:float('inf') for b in grid} for s in orientation}
    worst,idx = 0.,0
    for band,(w,points) in grid.items():
        for a in (.396,.4,.404):
            for offset in (-.005,0.,.005):
                reg = sensitivity(a,offset)
                for d in points:
                    c = [j/1e12 for j in weights[idx]]
                    norm = fsum(abs(t) for t in c)
                    mismatch = max(abs((u-v)*f-fsum(x*y for x,y in zip(row,c)))
                                   for u,v,f,row in zip(kernel(w),kernel(d),reg,matrix,strict=True))
                    interpolation = ((2.+1.44*norm)*.005**2+.36*(12*.004**2+6*.005**2)
                                     +1.022*.005**2)/8
                    pen = 115.532*(mismatch+interpolation+1e-11)+.021*norm/gain
                    worst = max(worst,abs(pen-locked[idx]/1e12))
                    for s in orientation:
                        y = data[s+'-'+arm]['freq']
                        score = 1000*(fsum(x*h for x,h in zip(c,y,strict=True))/gain-pen)
                        low[s][band] = min(low[s][band],score)
                    idx += 1
    assert len(weights)==idx==len(locked)==2898 and worst<2e-9
    print(f'{arm} | {idx} penalty checks. Largest numerical deviation {worst:.4g} meV.')
    return low


def main():
    data = {s+'-'+a:extract(s+'-'+a) for s in orientation for a in arms}
    terminals = sum(v['terminals'] for v in data.values())
    paid = sum(v['paid'] for v in data.values())
    ticks = sum(v['ticks'] for v in data.values())
    assert (paid,ticks,terminals)==(104,943200,36)
    print(f'{paid} paid commands plus four resets. {ticks} ticks. {terminals} terminals including HOME.')
    low = {a:regrade(a,data) for a in arms}
    archived = read(records/'decisions.json')['rows']
    for key,row in data.items():
        slot,arm = key.split('-')
        old = archived[key]
        assert row['freq']==old['paired_Hz']
        assert abs(float(old['receiver']['max_terminal_abs_error_Hz_le'])-row['worst'])<1e-12
        assert abs(float(old['receiver']['max_pair_abs_error_Hz_le'])-row['difference'])<1e-12
        assert abs(float(old['pose_bounds']['terminal_A_le'])-row['pose'])<3e-15
        assert row['ticks']==old['ticks'] and row['paid']==old['paid_cmds']
        bound = low[arm][slot]
        for b,v in bound.items():
            assert abs(v-float(old['certificate']['guaranteed_lower_ueV'][b]))<.000005
        win = [b for b,v in bound.items() if v>1]
        assert win==[old['decision']]==[{'A':'far','B':'near'}[slot]]
        print(f"{key} | force-integral pair error {row['difference']*1e6:.6f} microHz | "
              f"{win[0]} {bound[win[0]]:.5f} micro-eV")
    singleton_example(data)
    print('Numerical cross-check passed.')


if __name__=='__main__':
    main()
