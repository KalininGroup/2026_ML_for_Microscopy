"""Control layer uses only a relative setting, measured images and remaining credit."""
from increment import Walk, End, sign, predict
from controller import ZERO,shift
from early import hint
from escape import propose,trial
from collections import Counter
import numpy as np

def verify_cost(s):
    missing=sum(shift(s.p,k,d)not in s.obs for k in range(3)for d in (-1,1))
    return 2*missing+6

def test_trip(s,moves,info,stage):
    assert s.p==s.best and 2*len(moves)<=s.left
    info[stage]=1
    info[stage+'_k']=len(moves)
    info[stage+'_at']=s.limit-s.left
    info[stage+'_p']=s.p
    sub=Counter()
    def buy(d):
        info[stage+'_paid']+=1
        return s.acquire(d)
    q=trial(s.obs.copy(),s.p,buy,moves,sub,'direct')
    s.left-=sub['spent']
    if sub['accepted']:
        s.p=s.best=q
        info[stage+'_keep']=1
        return True
    assert s.p==q
    return False

def probe(s,arm,info):
    if s.best!=s.p or s.checked() or s.left<4 or info['early']:return False
    moves=hint(s.obs,s.p)
    if not moves or 2*len(moves)>s.left:return False
    need=2*len(moves)+verify_cost(s)
    info['eligible']=1
    if arm=='check_only':need-=6
    if arm in ('reserve','reserve_only','check_only') and s.left<need:
        info['deferred']=1
        return False
    info['missing']=(verify_cost(s)-6)//2
    return test_trip(s,moves,info,'early')

def after(s,arm,info):
    moves=propose(s.obs,s.p,'direct')
    if moves and s.left>=2*len(moves):
        if test_trip(s,moves,info,'late'):return
    if arm=='both2' and s.step==2:
        p=s.p
        loss=[s.score(p)-s.score(shift(p,0,d)) if shift(p,0,d) in s.obs else float('inf') for d in (-1,1)]
        directions=[-2,2]if loss[0]<=loss[1]else [2,-2]
        probes=[d for d in directions if shift(p,0,d)not in s.obs]
        if s.left>=2*len(probes):
            for stage,d in zip(('spare','second'),probes):
                if test_trip(s,[(0,d)],info,stage):return
        return
    if arm in ('focus2','reverse2') and s.left>=2 and s.step==2:
        pair=[shift(s.p,0,d)for d in (-1,1)]
        if any(q not in s.obs for q in pair):return
        loss=[s.score(s.p)-s.score(q) for q in pair]
        if min(loss)<=0 or 3*min(loss)>max(loss):return
        d=2 if loss[1]<loss[0]else -2
        if arm=='reverse2':d=-d
        if shift(s.p,0,d)not in s.obs:test_trip(s,[(0,d)],info,'spare')
        return
    if arm!='spare' or s.left<4 or not s.checked():return
    for option in ('two','unfiltered'):
        alt=propose(s.obs,s.p,option)
        if alt and alt!=moves and 2*len(alt)<=s.left:
            test_trip(s,alt,info,'spare')
            return

def tune(first,acquire,cap,step,parent,net,arm,info):
    s=Walk(first,acquire,cap,step,17);s.limit=cap
    pred=ZERO
    try:
        if parent=='net':
            for q in [(-1,0,0),(1,0,0)]:s.move(q)
            x=np.concatenate([s.obs[q][1:]-first[1:]for q in [(-1,0,0),(1,0,0)]])
            pred=tuple(int(k)for k in np.rint(np.clip(predict(net,x),-2,2)))
            s.move(pred)
        while True:
            p=s.p
            for k in range(3):
                s.line(k,sign(pred[k]-s.p[k]) or sign(pred[k]) or 1)
            if arm in ('reserve','reserve_only','restore','simple','check_only') and probe(s,arm,info):return
            if s.p==p:break
    except End:pass
    s.finish()
    if arm in ('reserve_only','simple') and info['early']:return
    after(s,arm,info)
