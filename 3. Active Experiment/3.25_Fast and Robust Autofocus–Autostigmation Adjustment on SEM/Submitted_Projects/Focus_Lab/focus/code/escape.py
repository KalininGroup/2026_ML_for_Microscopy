"""Use measured relative offsets only. A retreat always pays for all moves."""
import random
from controller import ZERO,shift
from increment import Walk,End,cost
def plus(p,d):
    return tuple(i+j for i,j in zip(p,d))
def propose(obs,p,method):
    choices=[]
    center=obs[p][17]
    for k in range(3):
        q=[shift(p,k,d) for d in (-1,1)]
        if any(a not in obs for a in q):return []
        drops=[float(center-obs[a][17]) for a in q]
        if min(drops)<=0:return []
        direction=1 if drops[1]<drops[0]else -1
        if 3*min(drops)<=max(drops) or method in ('unfiltered','two'):
            choices.append((min(drops),k,direction))
    if len(choices)<2:return []
    return [(k,d) for _,k,d in sorted(choices)[:2 if method=='two' else 3]]
def trial(obs,p,request,moves,info,method):
    """Call only if there are enough paid requests to return from the endpoint."""
    here=p
    trace=[]
    for k,d in moves:
        step=shift(ZERO,k,d)
        here=plus(here,step)
        trace.append(step)
        info['spent']+=1
        obs[here]=request(step)
        if method=='first_better' and obs[here][17]>obs[p][17] and obs[here][0]>obs[p][0]:
            info['accepted']=1
            return here
    improved=obs[here][17]>obs[p][17]
    if improved and (obs[here][0]>obs[p][0] or method=='weak_only'):
        info['accepted']=1
        return here
    for step in reversed(trace):
        inv=tuple(-d for d in step)
        here=plus(here,inv)
        info['spent']+=1
        obs[here]=request(inv)
    assert here==p
    return p
def extend(obs,p,request,left,method,info,coin):
    if method=='stay':return
    if method in ('check','stair','stair_random','stair_mask'):
        return stairs(obs,p,request,left,method,info,coin)
    moves=propose(obs,p,method)
    if not moves:return
    info['flag']=1
    if left<2*len(moves):return
    if method in ('random','mask'):
        moves=[(k,d if coin&(1<<k) else -d) for k,d in moves]
    info['attempt']=1
    info['k']=len(moves)
    trial(obs,p,request,moves,info,method)

def stairs(obs,p,request,left,method,info,coin):
    """Same eligibility and completion check in all three arms."""
    unseen=[shift(p,k,d) for k in range(3) for d in (-1,1) if shift(p,k,d) not in obs]
    if left<6+2*len(unseen):return
    def buy(d):
        info['spent']+=1
        return request(d)
    s=Walk(obs[p],buy,left+1,1,17)
    s.obs=obs
    s.p=s.best=p
    def refine():
        try:
            while True:
                loc=s.p
                for k in range(3):s.line(k,1)
                if s.p==loc:break
        except End:pass
        s.finish()
    for q in unseen:
        s.move(q)
        if s.best!=p:
            info['completion']=1
            return refine()
        s.move(p)
    moves=propose(obs,p,'unfiltered')
    if not moves:return
    info['flag']=1
    if method=='check':return
    assert len(moves)==3 and s.left>=6
    info['attempt']=1
    back=[]
    for i,(k,d)in enumerate(moves,1):
        if method in ('stair_random','stair_mask') and not (coin&(1<<k)):d=-d
        info['k']=i
        back.append(s.p)
        s.move(shift(s.p,k,d))
        if s.best!=p:
            info['accepted']=1
            return refine()
    for q in reversed(back):s.move(q)
    assert s.p==p
