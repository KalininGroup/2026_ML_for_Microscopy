from common import *
from increment import Walk,End,shift,sign,predict,cost,ZERO
from focus_first import anis
from policy import after
class Hybrid(Walk):
    def score(self,p):
        u=self.obs[p]
        if self.strategy=='blend':return .5*(u[0]+u[17])
        if self.strategy=='scale':return u[0]
        if self.strategy=='power':return u[18]
        return u[17]

def route(first,acquire,cap,rule,net,matrix,rng,info):
    hist=[(ZERO,first)]
    def buy(d):
        y=acquire(d)
        p=tuple(a+b for a,b in zip(hist[-1][0],d));hist.append((p,y))
        return y
    s=Hybrid(first,buy,cap,2,17);s.limit=cap;s.strategy=rule
    try:
        s.line(0,1)
        initial=True
        while True:
            p=s.p
            a,b=shift(p,0,-1),shift(p,0,1)
            direction=[1,1]
            if a in s.obs and b in s.obs:
                orient=(anis(s.obs[b])-anis(s.obs[a]))@matrix
                direction=[sign(k)or 1 for k in orient]
                if initial:
                    x=np.concatenate([s.obs[q][1:]-s.obs[p][1:]for q in (a,b)])
                    raw=predict(net,x)
                    for k in (1,2):
                        move=int(np.rint(np.clip(raw[k],-2,2)))
                        if move and sign(move)==direction[k-1]:s.move(shift(s.p,k,move))
            initial=False
            s.line(1,direction[0]);s.line(2,direction[1])
            if rule=='lazy':
                for _ in range(cap):
                    before=s.p
                    s.line(1,direction[0]);s.line(2,direction[1])
                    if s.p==before:break
            focused=s.line(0,1)
            if s.p==p:break
    except End:pass
    s.finish()
    if rule in ('local','randlocal') and s.left>=3 and s.checked():
        alternatives=[shift(s.p,k,j)for k in range(3)for j in (-1,1)]
        if all(s.obs[q][17]<s.obs[s.p][17] for q in alternatives):
            target=max(alternatives,key=lambda q:s.obs[q][0])
            if s.obs[target][0]>s.obs[s.p][0]:
                if rule=='randlocal':
                    # Free randomization, same switching condition and action menu.
                    import random
                    target=random.Random(info['draw']).choice(alternatives)
                initial=s.p
                s.strategy='scale'
                s.move(target)
                if s.p==s.best:
                    try:
                        for k in (0,1,2):s.line(k,1)
                    except End:pass
                s.finish()
    if rule=='recenter':
        # Revisit the strongest multiscale observation as a secondary local-search centre.
        best=max(s.obs,key=lambda q:s.obs[q][0])
        if best!=s.p and s.left>=cost(s.p,best,2)+2:
            s.strategy='scale';s.best=best
            s.move(best,False)
            try:
                for k in (0,1,2):
                    s.line(k,1)
            except End:pass
            s.finish()
    after(s,'late',info)
    if not info['late_keep'] and len(hist)+2<=cap:
        p=hist[-1][0];prior=dict(hist[:info['late_at']]if info['late']else hist)
        lo=shift(p,0,-1);hi=shift(p,0,1)
        if lo in prior and hi in prior:
            pivot=prior[p];loss=[pivot[17]-prior[x][17]for x in (lo,hi)]
            d=2 if loss[1]<loss[0]else -2
            if min(loss)>0 and 3*min(loss)<=max(loss)and shift(p,0,d)not in prior:
                info['probe']=1
                trial=buy((d,0,0))
                if trial[17]>pivot[17] and trial[0]>pivot[0]:info['keep']=1
                else:buy((-d,0,0))
    target,peak=max(hist,key=lambda item:item[1][0])
    current,last=hist[-1]
    if current!=target and peak[0]>last[0]and cost(current,target,2)<=cap-len(hist):
        for k in range(3):
            while hist[-1][0][k]!=target[k]:
                gap=target[k]-hist[-1][0][k]
                buy(shift(ZERO,k,max(-2,min(gap,2))))
    assert len(hist)<=cap

