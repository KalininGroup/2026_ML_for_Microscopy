"""Image-only AFAS variants. Only the evaluator knows the absolute setting."""
from collections import Counter
import numpy as np
from controller import ZERO,shift
from increment import Walk,End,sign,predict,cost
from policy import after
from combined import drive

def anis(x):
    a=x[1:17].reshape(4,4)
    return (a[:,0::2]-a[:,1::2]).mean(axis=0)

def tune_focus(first,acquire,cap,rule,net,matrix,rng,info,mask=3,fixed=False):
    if rule=='combined':return drive(first,acquire,net,cap,'combined',info)
    history=[(ZERO,first)]
    def buy(d):
        frame=acquire(d)
        p=history[-1][0]
        history.append(((p[0]+d[0],p[1]+d[1],p[2]+d[2]),frame))
        return frame
    s=Walk(first,buy,cap,2,17);s.limit=cap
    try:
        # Focus ascent is paid and uses the same measured line search as the reference.
        s.line(0,1)
        initial=True
        while True:
            p=s.p
            a,b=shift(p,0,-1),shift(p,0,1)
            direction=[1,1]
            if a in s.obs and b in s.obs:
                if rule=='coin':direction=[rng.choice((-1,1)) for _ in range(2)]
                elif rule!='plain':
                    orient=(anis(s.obs[b])-anis(s.obs[a]))@matrix
                    direction=[sign(k)or 1 for k in orient]
                    if rule=='negate':direction=[-d for d in direction]
                if initial and rule in ('jump1','jump2','signnet','agreement'):
                    x=np.concatenate([s.obs[q][1:]-s.obs[p][1:]for q in (a,b)])
                    raw=predict(net,x)
                    limit=1 if rule=='jump1'else 2
                    proposed=[int(np.rint(np.clip(raw[k],-limit,limit)))for k in (1,2)]
                    info['dx'],info['dy']=proposed
                    info['match']=sum(1<<j for j in range(2)if sign(proposed[j])==direction[j])
                    info['origin']=p
                    info['ready']=1
                    info['spent']=len(history)
                    for k in (1,2):
                        move=int(np.rint(np.clip(raw[k],-limit,limit)))
                        if not mask&(1<<(k-1)):move=0
                        if rule=='agreement' and sign(move)!=direction[k-1]:move=0
                        if move:
                            if not fixed:direction[k-1]=sign(move)
                            if rule!='signnet':s.move(shift(s.p,k,move))
            initial=False
            s.line(1,direction[0]);s.line(2,direction[1])
            focused=s.line(0,1)
            if s.p==p or (rule in ('short','legacy') and not focused):break
    except End:pass
    s.finish()
    if rule=='legacy':return
    after(s,'late',info)
    # Use history only. A late trip isolates its new measurements.
    if not info['late_keep'] and len(history)+2<=cap:
        p=history[-1][0];prior=dict(history[:info['late_at']]if info['late']else history)
        lo=shift(p,0,-1);hi=shift(p,0,1)
        if lo in prior and hi in prior:
            pivot=prior[p];loss=[pivot[17]-prior[x][17]for x in (lo,hi)]
            d=2 if loss[1]<loss[0]else -2
            if min(loss)>0 and 3*min(loss)<=max(loss)and shift(p,0,d)not in prior:
                info['probe']=1
                trial=buy((d,0,0))
                if trial[17]>pivot[17] and trial[0]>pivot[0]:info['keep']=1
                else:buy((-d,0,0))
    target,peak=max(history,key=lambda item:item[1][0])
    current,last=history[-1]
    if current!=target and peak[0]>last[0]and cost(current,target,2)<=cap-len(history):
        info['override']=1
        for k in range(3):
            while history[-1][0][k]!=target[k]:
                gap=target[k]-history[-1][0][k]
                buy(shift(ZERO,k,max(-2,min(gap,2))))
                info['return_cost']+=1
    assert len(history)<=cap

