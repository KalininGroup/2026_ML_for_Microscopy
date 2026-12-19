"""Recorded-box wrapper for the archived controller. All policy positions are relative."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frames import *
from policy import displace
Z=(0,0,0)
def add(a,b):return (a[0]+b[0],a[1]+b[1],a[2]+b[2])
def sub(a,b):return (a[0]-b[0],a[1]-b[1],a[2]-b[2])
def box(a,b):return product(*(range(i,j+1)for i,j in zip(a,b)))
def ok(p,a,b):return a[0]<=p[0]<=b[0] and a[1]<=p[1]<=b[1] and a[2]<=p[2]<=b[2]
def valid_pair(p,a,b):return ok(p,a,b) and a[0]<p[0]<b[0]
def crop(m,c):return sub(c,(m,m,m)),add(c,(m,m,m))
def vec(x):return tuple(map(int,x))
def command(x):return vec(-np.rint(x).astype(int).clip(-3,3))
def build(features,model):
    score={q:float(np.logaddexp(x[0::4],x[1::4]).mean())for q,x in features.items()}
    keys=[q for q in features if displace(q,0,-1) in features and displace(q,0,1) in features]
    data=np.stack([pair(features[displace(q,0,-1)],features[displace(q,0,1)])for q in keys])
    pred=model.predict(data)
    assert np.isfinite(pred).all()
    return score,dict(zip(keys,map(command,pred)))
class Recorded:
    """There is no synth/wrap/clip at the acquisition layer. Exit consumes a request."""
    cap=25
    def __init__(self,q,bounds,score,jumps,rule='camera',trace=False):
        self._q=q
        self.lower,self.upper=(sub(b,q)for b in bounds)
        assert self.allows(Z)
        self._scores,self._jumps=score,jumps
        self.rule=rule
        self.pos=Z
        self.n=1
        self.paid=1
        self.travel=0
        self.path=[Z] if trace else None
        self.seen={Z}
    def allows(self,x):return ok(x,self.lower,self.upper)
    def clip(self,x):return tuple(max(a,min(b,v))for a,b,v in zip(self.lower,self.upper,x))
    def price(self,x):
        if self.rule=='axes':return max(1,sum((abs(i-j)+1)//2 for i,j in zip(x,self.pos)))
        return 1
    def go(self,x):
        cost=self.price(x)
        if self.n+cost>self.cap:raise Limit()
        self.n+=cost
        self.paid+=1
        self.travel+=abs(x[0]-self.pos[0])+abs(x[1]-self.pos[1])+abs(x[2]-self.pos[2])
        self.pos=x
        if self.path is not None:self.path.append(x)
        if not self.allows(x):raise AreaExit()
        self.seen.add(x)
    def val(self):
        assert self.allows(self.pos)
        return self._scores[add(self._q,self.pos)]
    def jump(self,origin):
        lo,hi=displace(origin,0,-1),displace(origin,0,1)
        assert lo in self.seen and hi in self.seen and self.pos==hi
        return self._jumps[add(self._q,origin)]
    def receipt(self,reason):
        end=add(self._q,self.pos)
        assert (reason=='exit')== (not self.allows(self.pos))
        assert 1<=self.paid<=self.n<=self.cap
        return (*end,self.n,self.paid,self.travel,len(self.seen),REASONS.index(reason))
REASONS=('fixed','guard','exit','truncated','prior')
FIELDS=('end_z','end_x','end_y','cost','images','travel','unique','reason')
def bounded(ep,mode,steps=(1,),control=None):
    """Same score and cached search as efficient.fast, with explicit relative limit checks."""
    cur=ep.pos
    known={cur:ep.val()}
    def pay(x):
        assert ep.allows(x)
        ep.go(x)
        known[x]=ep.val()
    def finish(reason):
        if cur!=ep.pos:pay(cur)
        return reason
    if mode!='search':
        for k in range(2):
            lo,hi=displace(cur,0,-1),displace(cur,0,1)
            if not ep.allows(lo) or not ep.allows(hi):break
            if ep.n+ep.price(lo)+2>ep.cap:return finish('guard')
            pay(lo);pay(hi)
            a=ep.jump(cur) if mode=='learn' else control[k]
            goal=ep.clip(add(cur,a))
            if ep.n+ep.price(goal)>ep.cap:return finish('guard')
            pay(goal);cur=goal
            if not any(a) and mode!='probe':break
    for inc in steps:
        changed=True
        while changed:
            changed=False
            for j in range(3):
                pivot=cur
                for d in (-inc,inc):
                    x=displace(pivot,j,d)
                    if not ep.allows(x):continue
                    if x not in known:
                        ret=1 if ep.rule!='axes'else sum((abs(m-n)+1)//2 for m,n in zip(x,cur))
                        if ep.n+ep.price(x)+ret>ep.cap:return finish('guard')
                        pay(x)
                    if known[x]>known[cur]:
                        if ep.pos!=x and ep.n+ep.price(x)>ep.cap:return finish('guard')
                        cur=x;changed=True
    return finish('fixed')
def prior(ep,read_scores=False):
    """Use only the relative bounds, the public crop design and optionally the four-scale score."""
    widths=sub(ep.upper,ep.lower)
    if len(set(widths))==1:
        m=widths[0]//2
        r=sub((m,m,m),ep.upper)
        candidates=[sub(Z,add(r,c))for c in product((-1,1),repeat=3) if max(map(abs,add(r,c)))<=m]
    else:
        j=widths.index(min(widths))
        mid=[(a+b)//2 for a,b in zip(ep.lower,ep.upper)]
        candidates=[]
        for u in (ep.lower[j]+1,ep.upper[j]-1):
            mid[j]=u
            candidates.append(tuple(mid))
    assert candidates and all(ep.allows(x)for x in candidates)
    best=candidates[0]
    if read_scores:
        high=-float('inf')
        for x in candidates:
            if x!=ep.pos:ep.go(x)
            val=ep.val()
            if val>high:best,high=x,val
    if ep.pos!=best:ep.go(best)
    return 'prior'

