"""Policy side only. Frames are observation vectors, actions are relative."""
from trust import *
class Enough(Exception):pass

def run(first,buy,net,cap,rule,model=None,stats=None):
    if stats is None:stats=Counter()
    obs={Z:first}
    high=first[0]
    logical=actual=Z
    paid=1
    def move(d):
        nonlocal actual,paid
        assert paid<cap
        actual=add(actual,d);paid+=1
        return buy(d)
    def reach(goal):
        frame=None
        for k in range(3):
            while actual[k]!=goal[k]:
                gap=goal[k]-actual[k]
                frame=move(tuple(max(-2,min(gap,2))if i==k else 0 for i in range(3)))
        return frame
    def ask(d):
        nonlocal logical,high
        logical=add(logical,d)
        if rule=='cache':
            if logical in obs:return obs[logical]
            frame=reach(logical)
            assert frame is not None
        else:frame=move(d)
        obs[logical]=frame
        high=max(high,frame[0])
        if rule not in ('late','combined','cache'):
            q=eligible(obs,logical,high)
            if q is not None:
                x,n,bracket,weak=describe(frame,q)
                val=score(model,x)if model is not None else -1
                if stop(rule,val,n,bracket,weak,x):
                    stats['certified']=1;stats['score']=val
                    raise Enough()
        return frame
    try:drive(first,ask,net,cap,'late'if rule=='late'else 'combined',stats)
    except Enough:pass
    if rule=='cache':reach(logical)
    assert actual==logical

def stop(rule,val,n,bracket,weak,x):
    if rule=='four':return n>=4 and bracket and weak
    if rule=='six':return n==6 and weak
    if rule=='simple':return True
    if rule=='trust':return val>=.975
    if rule=='medium':return val>=.90
    if rule=='unanimous':return val>=1-1.e-12
    raise ValueError(rule)

