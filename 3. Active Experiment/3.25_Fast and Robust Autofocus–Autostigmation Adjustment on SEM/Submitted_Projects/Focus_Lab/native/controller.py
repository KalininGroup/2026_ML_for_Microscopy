"""Control uses observed descriptors, relative actions and a request counter only."""
import numpy as np
from itertools import product
from signals import predict,scalar_frame
ZERO=(0,0,0)
def diff(p,q):
    return p[0]-q[0],p[1]-q[1],p[2]-q[2]
def shift(p,k,d):
    a=list(p);a[k]+=d
    return tuple(a)
def steps(a,b,joint):
    change=diff(b,a)
    counts=[(abs(i)+1)//2 for i in change]
    return max(counts) if joint else sum(counts)

def next_move(p,q,joint):
    d=diff(q,p)
    v=tuple(max(-2,min(i,2)) for i in d)
    if joint:return v
    k=max(range(3),key=lambda j:abs(d[j]))
    return shift(ZERO,k,v[k])

class Session:
    def __init__(self,x,acquire,cap,joint,score=0):
        self.pos=ZERO
        self.seen={ZERO:x}
        self.acquire=acquire
        self.left=cap-1
        self.joint=joint
        self.score=score
    def cost(self,p,q):
        return steps(p,q,self.joint)
    def visit(self,q):
        assert self.cost(self.pos,q)<=self.left
        while self.pos!=q:
            d=next_move(self.pos,q,self.joint)
            self.left-=1
            obs=self.acquire(d)
            self.pos=tuple(a+b for a,b in zip(self.pos,d))
            self.seen[self.pos]=obs
    def value(self,p):
        v=self.seen[p]
        if self.score==1:return float(v[-1]+v[-2])
        if self.score==2:return float(v[-2])
        return float(v[0])
    def finish(self):
        # A return is a real command and must fit the remaining budget.
        best=max((p for p in self.seen if self.cost(self.pos,p)<=self.left),key=self.value)
        self.visit(best)
        return 'best_seen'

def sweep(s,scales):
    for stride in scales:
        moved=True
        while moved:
            moved=False
            for k in range(3):
                p=s.pos
                for target in [shift(p,k,-stride),shift(p,k,stride)]:
                    if target in s.seen:continue
                    if s.cost(s.pos,target)+s.cost(target,p)>s.left:return s.finish()
                    s.visit(target)
                best=max([p,shift(p,k,-stride),shift(p,k,stride)],key=s.value)
                if s.cost(s.pos,best)>s.left:return s.finish()
                s.visit(best)
                moved|=best!=p
    return 'peak'

def estimate(s,p,probes,model):
    if model is not None:
        if model['mu'].size==36:
            pivot=scalar_frame(s.seen[p])[1:]
            x=np.concatenate([scalar_frame(s.seen[a])[1:]-pivot for a in probes])
        else:x=np.concatenate([s.seen[a][1:]-s.seen[p][1:] for a in probes])
        return tuple(int(k) for k in np.rint(np.clip(predict(model,x),-2,2)))
    out=[]
    base=s.value(p)
    for k in range(3):
        a,b=[s.value(q)-base for q in probes[2*k:2*k+2]]
        # Parabolic interpolation near a peak. Move one step on nonconcave responses.
        if a+b < -1e-10:
            d=int(round(max(-2.,min(2.,(a-b)/(2*(a+b))))))
        else:d=int(b>a)-int(b<a)
        out.append(d)
    return tuple(out)

def control(x,acquire,cap,arm,models,seed=0):
    joint=not arm.endswith('_axis')
    variant=arm.removesuffix('_axis')
    score={'polar':1,'lmin':2,'lmin_quad':2}.get(variant,0)
    s=Session(x,acquire,cap,joint,score)
    if variant in ('classical','coarse','polar','lmin'):
        return sweep(s,(2,1) if variant=='coarse' else (1,))
    assert variant in ('learned','augmented','random','quadratic','once','no_direction','scalar','lmin_quad','seed2','seed3')
    model=None if variant in ('quadratic','lmin_quad') else models[{'augmented':1,'scalar':2,'seed2':3,'seed3':4}.get(variant,0)]
    centers=set()
    if variant=='random':rng=np.random.default_rng(seed)
    # Anchor each measurement at the most recent correction. Reuse an observation
    # only if those pixels were already acquired during the same deterministic run.
    for turn in range(1 if variant=='once' else 6):
        p=s.pos
        if p in centers:break
        centers.add(p)
        probes=[shift(p,k,i) for k in range(3) for i in (-1,1)]
        for t in probes:
            if t not in s.seen:
                if s.cost(s.pos,t)+s.cost(t,p)>s.left:return s.finish()
                s.visit(t)
        d=estimate(s,p,probes,model)
        if not any(d):
            s.visit(p)
            if all(s.value(p)>=s.value(t) for t in probes):return 'zero_prediction'
            return sweep(s,(1,))
        if variant=='random':
            d=tuple(int(j) for j in (np.abs(d)*rng.choice([-1,1],size=3)))
        if variant=='no_direction':
            s.visit(p)
            break
        q=tuple(a+b for a,b in zip(p,d))
        if q in centers or s.left<s.cost(s.pos,q):return s.finish()
        s.visit(q)
    return sweep(s,(1,))

