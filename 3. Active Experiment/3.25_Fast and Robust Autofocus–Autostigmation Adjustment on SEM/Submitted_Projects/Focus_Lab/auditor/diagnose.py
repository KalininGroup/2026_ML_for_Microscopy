"""Finite designs with nonuniform starts and per-axis step sizes. No microscope access."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
import json
if __package__:
    from .geometry import placements, point
    from .visible import audit
else:
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from geometry import placements, point
    from visible import audit


def triple(seq):
    a=tuple(Fraction(str(x)) for x in seq)
    if len(a)!=3:
        raise ValueError('Expected three coordinates')
    return a


def grids(specs, *, reveal_step=True):
    """Expand a list of world-coordinate boxes to weighted relative observations.

    Each box has lower, upper, step and target triples, optional positive mass
    and optional starts as [[position, mass], ...]. Start weights are normalized
    within the box. Grid indices and bounds are inclusive. Include visible step sizes by default.
    """
    for b in specs:
        origin=triple(b['lower'])
        step=triple(b['step'])
        if min(step)<=0:
            raise ValueError('Step sizes must be positive')
        def to_index(q):
            a=tuple((u-v)/s for u,v,s in zip(triple(q),origin,step))
            if any(x.denominator!=1 for x in a):
                raise ValueError('A point is off the specified lattice')
            return tuple(map(int,a))
        top=to_index(b['upper'])
        target=to_index(b['target'])
        if any(t<0 or t>m for t,m in zip(target,top)):
            raise ValueError('Target outside the grid')
        mass=Fraction(str(b.get('mass',1)))
        if mass<=0:
            raise ValueError('Mass must be positive')
        if 'starts' in b:
            cases=[(to_index(p),Fraction(str(w))) for p,w in b['starts']]
            total=sum(w for _,w in cases)
            if not cases or min(w for _,w in cases)<=0:
                raise ValueError('Empty distribution or nonpositive start weight')
        else:
            total=(top[0]+1)*(top[1]+1)*(top[2]+1)
            cases=((r,1) for r in product(*(range(n+1) for n in top)))
        for r,w in cases:
            if any(x<0 or x>y for x,y in zip(r,top)):
                raise ValueError('Start outside the grid')
            row=(tuple(-v for v in r),tuple(m-v for m,v in zip(top,r)),tuple(t-v for t,v in zip(target,r)),mass*w/total)
            yield (*row,step) if reveal_step else row


def translated_ceiling(m):
    if type(m) is not int or m<1:
        raise ValueError('Expected positive integer half-width')
    return Fraction((2*m+1)**3,8*(2*m)**3)


def diagnose(cases,budget=25,maximum=0.02):
    """Apply a declared threshold to a finite static information model."""
    if not 0<=maximum<=1:
        raise ValueError('Ceiling threshold must be a probability')
    blind=Counter()
    centered=Fraction()
    def stream():
        nonlocal centered
        for lower,upper,target,w,*visible in cases:
            lo,hi,y=map(point,(lower,upper,target))
            w=Fraction(str(w))
            blind[y]+=w
            if all(a+b==2*t for a,b,t in zip(lo,hi,y)):
                centered+=w
            yield (lo,hi,y,w,*visible)
    a=audit(stream(),budget)
    base=float((blind[(0,0,0)] if budget==1 else max(blind.values()))/sum(blind.values()))
    a.update(threshold=maximum,verdict='PASS' if a['blind_stop']<=maximum else 'FAIL',
             centered_mass=float(centered/sum(blind.values())),
             unique_target_mass=a['support_mass'].get(1,0.0),
             best_constant_guess=base,
             information_gain=max(0.0,a['blind_stop']-base) if budget>1 else None,
             scope='Static relative bounds and any supplied visible step sizes. Every legal destination costs one request. No pixel or sequential feedback. Initial frame charged.')
    return a


def svg(result):
    fields=[('Blind final stop','blind_stop'),('Blind visit','blind_visit'),
            ('Centered target','centered_mass'),('Unique target given inputs','unique_target_mass')]
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="724" height="242" viewBox="0 0 724 242" role="img">',
           '<title>Image-blind probabilities with static bounds</title><rect width="724" height="242" fill="white"/>',
           '<g fill="#132f40" font-family="sans-serif" font-size="15">',
           f'<text x="16" y="28" font-weight="bold">Static bounds · {result["budget"]} requests · {result["verdict"]} at {result["threshold"]:.2%}</text>']
    for i,(label,key) in enumerate(fields):
        y=46+i*41
        lines.extend([f'<text x="16" y="{y+16}">{label}</text>',
                      f'<rect x="236" y="{y}" width="372" height="22" fill="#e0e9ef"/>',
                      f'<rect x="236" y="{y}" width="{372*result[key]:.4f}" height="22" fill="#00796b"/>',
                      f'<text x="628" y="{y+16}">{result[key]:.2%}</text>'])
    lines.append('<text x="16" y="230">Static observations only. A visit does not establish a correct stop.</text></g></svg>')
    return '\n'.join(lines)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--json',type=Path)
    source.add_argument('--design',choices=['balanced','translated','wall'])
    parser.add_argument('--width',type=int)
    parser.add_argument('--budget',type=int,default=25)
    parser.add_argument('--max-stop',type=float,required=True)
    parser.add_argument('--plot',type=Path)
    opt=parser.parse_args()
    try:
        cases=grids(json.loads(opt.json.read_text(encoding='utf-8-sig'))) if opt.json else placements(opt.design,opt.width)
        if opt.design=='balanced' and opt.width not in range(2,8):
            raise ValueError('Use width 2–7 for the enumerated CLI example')
        answer=diagnose(cases,opt.budget,opt.max_stop)
        if opt.plot:
            with opt.plot.open('x',encoding='utf8') as out:out.write(svg(answer))
        print(json.dumps(answer,indent=2))
    except (ValueError,TypeError,KeyError,OSError,ZeroDivisionError) as e:
        parser.error(str(e))
