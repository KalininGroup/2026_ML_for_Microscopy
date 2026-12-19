"""Controller-side checks on three integer axes. No hardware commands or interlocks."""
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from operator import index

ZERO=(0,0,0)


def xyz(values):
    seq=tuple(values)
    if len(seq)!=3 or any(isinstance(v,bool) for v in seq):
        raise ValueError('Expected three integer grid indices')
    return tuple(index(v) for v in seq)


def plus(p,d):
    return p[0]+d[0],p[1]+d[1],p[2]+d[2]


def minus(p,d):
    return p[0]-d[0],p[1]-d[1],p[2]-d[2]


@dataclass(frozen=True)
class Bounds:
    lower: tuple
    upper: tuple

    def __post_init__(self):
        for k in ('lower','upper'):
            object.__setattr__(self,k,xyz(getattr(self,k)))
        if any(a>b for a,b in zip(self.lower,self.upper)):
            raise ValueError('Inverted bounds')

    def contains(self,point):
        return all(a<=v<=b for a,v,b in zip(self.lower,xyz(point),self.upper))

    def resolve(self,point,*,outside='reject'):
        """Return the requested absolute grid coordinate, a clipped coordinate, or None."""
        if outside not in ('reject','clip','skip'):
            raise ValueError('Unknown outside behavior')
        q=xyz(point)
        if self.contains(q):
            return q
        if outside=='skip':
            return None
        if outside=='clip':
            return tuple(min(max(x,a),b) for x,a,b in zip(q,self.lower,self.upper))
        raise ValueError('Proposed move exceeds the supplied travel limits')

    def step(self,position,delta,*,outside='reject'):
        """Validate current coordinates and return the permitted RELATIVE movement."""
        p=xyz(position)
        if not self.contains(p):
            raise ValueError('Current position is outside the supplied limits')
        q=self.resolve(plus(p,xyz(delta)),outside=outside)
        return None if q is None else minus(q,p)

    def wrap(self,request,*,outside='reject'):
        """Wrap request(position, delta) for a simulator. Caller supplies updated state."""
        def checked(position,delta):
            applied=self.step(position,delta,outside=outside)
            return None if applied is None else request(xyz(position),applied)
        return checked


@dataclass(frozen=True)
class Result:
    position: tuple
    reason: str
    path: tuple
    operations: tuple
    travel: int

    @property
    def requests(self):
        return len(self.path)


def run_search(acquire,score,limits,*,correction=None,steps=(1,),cap=25,probe_only=False,archived=False):
    """Bounded coordinate search using offsets relative to start.

    acquire(q) returns the measured payload at relative q. score(payload) is a scalar
    to maximize. correction(low, high) sees only a legal pair and returns a grid delta.
    For unguarded *offline* comparisons, limits=None and an acquisition outside the
    recorded domain must raise IndexError. No target label is accepted.
    """
    # archived=True reproduces the historical probe and landing charges.
    cap=index(cap)
    steps=tuple(index(s) for s in steps)
    if cap<1 or not steps or min(steps)<=0:
        raise ValueError('Require a positive budget and positive step sizes')
    if limits is not None and not limits.contains(ZERO):
        raise ValueError('Origin not in bounds')
    if probe_only and correction is not None:
        raise ValueError('Probe control takes no correction function')
    path=[]
    ops=[]
    known={}
    travel=0
    cur=ZERO
    class Outside(Exception): pass
    class InvalidScore(Exception): pass
    def pay(q,operation):
        nonlocal travel
        if len(path)>=cap or (limits is not None and not limits.contains(q)):
            raise RuntimeError('Invalid internal request')
        if path:
            travel+=sum(map(abs,minus(q,path[-1])))
        path.append(q)
        ops.append(operation)
        try:
            frame=acquire(q)
        except IndexError as e:
            if limits is not None or len(path)==1: raise
            raise Outside from e
        value=score(frame)
        if isinstance(value,bool) or not isinstance(value,Real) or not isfinite(value):
            raise InvalidScore
        known[q]=value
        return frame

    def stop(reason):
        if reason!='exit' and cur!=path[-1]:
            pay(cur,'return')
        return Result(path[-1],reason,tuple(path),tuple(ops),travel)

    try:
        pay(ZERO,'initial')
        if correction is not None or probe_only:
            for _ in range(2):
                lo,hi=plus(cur,(-1,0,0)),plus(cur,(1,0,0))
                if limits is not None and not (limits.contains(lo) and limits.contains(hi)):
                    break
                if len(path)+3>cap:
                    return stop('guard')
                a,b=pay(lo,'probe −'),pay(hi,'probe +')
                raw=ZERO if probe_only else correction(a,b)
                try:
                    move=xyz(raw)
                except (TypeError,ValueError,OverflowError):
                    return Result(path[-1],'invalid_correction',tuple(path),tuple(ops),travel)
                dest=plus(cur,move)
                landing=dest if limits is None else limits.resolve(dest,outside='clip')
                blocked=landing==cur
                if archived or landing!=path[-1]:
                    pay(landing,'land' if landing==dest else 'clipped landing')
                cur=landing
                if (move==ZERO or (blocked and not archived)) and not probe_only:
                    break
        for inc in steps:
            changed=True
            while changed:
                changed=False
                for axis in range(3):
                    pivot=list(cur)
                    for d in (-inc,inc):
                        target=pivot.copy()
                        target[axis]+=d
                        q=tuple(target)
                        if limits is not None and not limits.contains(q):
                            continue
                        if q not in known:
                            if len(path)+2>cap:
                                return stop('guard')
                            pay(q,'search')
                        if known[q]>known[cur]:
                            cur=q
                            changed=True
        return stop('fixed')
    except Outside:
        return stop('exit')
    except InvalidScore:
        # The attempted acquisition has already cost one request. Never move
        # again or label this position converged after losing a measurement.
        return Result(path[-1],'measurement_failure',tuple(path),tuple(ops),travel)

