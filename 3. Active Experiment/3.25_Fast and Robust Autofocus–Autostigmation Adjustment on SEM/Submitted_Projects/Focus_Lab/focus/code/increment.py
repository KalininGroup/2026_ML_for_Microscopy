"""Single-axis closed-loop correction. No evaluator state or absolute coordinates."""
import numpy as np
from controller import ZERO,shift
from signals import scalar_frame,predict

class End(Exception):pass
def sign(k):return int(k>0)-int(k<0)
def cost(p,q,step):
    return sum((abs(a-b)+step-1)//step for a,b in zip(p,q))
class Walk:
    def __init__(self,frame,acquire,cap,step,feature):
        self.p=self.best=ZERO
        self.left=cap-1
        self.step=step
        self.obs={ZERO:frame}
        self.acquire=acquire
        self.feature=feature
    def score(self,p):
        return self.obs[p][self.feature]
    def move(self,q,protect=True):
        while self.p!=q:
            axis=next(i for i in range(3)if q[i]!=self.p[i])
            gap=q[axis]-self.p[axis]
            d=sign(gap)*min(abs(gap),self.step)
            new=shift(self.p,axis,d)
            if protect and self.left<1+cost(new,self.best,self.step):raise End()
            assert self.left>0
            self.left-=1
            self.p=new
            self.obs[new]=self.acquire(shift(ZERO,axis,d))
            if self.score(new)>self.score(self.best):
                self.best=new
                if not protect:return
    def finish(self):
        self.move(self.best,False)
        assert self.p==self.best
    def checked(self):
        return all(shift(self.p,k,d) in self.obs for k in range(3) for d in (-1,1))
    def line(self,k,d):
        p=self.p
        for direction in (d,-d):
            here=p
            while True:
                q=shift(here,k,direction)
                if q not in self.obs:self.move(q)
                if self.score(q)<=self.score(here):break
                here=q
            if here!=p:
                self.move(here)
                return True
        self.move(p)
        return False

def controller(first,acquire,cap,step,arm,model,info):
    s=Walk(first,acquire,cap,step,0 if arm in ('line_trace','net_trace') else 17)
    try:
        if arm in ('cue','no_cue','random'):
            from angular import anis
            s.line(0,1)
            while True:
                p=s.p
                pair=[shift(p,0,d)for d in (-1,1)]
                direction=[1,1]
                if all(q in s.obs for q in pair):
                    if arm=='cue':
                        orient=(anis(s.obs[pair[1]])-anis(s.obs[pair[0]]))@model
                        direction=[sign(k) or 1 for k in orient]
                    elif arm=='random':
                        direction=[info['rng'].choice((-1,1)) for _ in range(2)]
                s.line(1,direction[0]);s.line(2,direction[1])
                if not s.line(0,1):
                    s.finish()
                    return 'retrim_checked' if s.checked() else 'retrim_unchecked'
        prediction=ZERO
        if arm not in ('line','line_trace'):
            minus,plus=(-1,0,0),(1,0,0)
            s.move(minus)
            s.move(plus)
            inputs=np.stack([first,s.obs[minus],s.obs[plus]])
            if arm=='scalar':inputs=scalar_frame(inputs)
            x=(inputs[1:,1:]-inputs[0,1:]).reshape(-1)
            raw=predict(model,x)
            prediction=tuple(int(i) for i in np.rint(np.clip(raw,-2,2)))
            if arm=='focus':prediction=(prediction[0],0,0)
            if arm=='signs':
                prediction=(prediction[0],*(abs(k)*info['rng'].choice((-1,1)) for k in prediction[1:]))
            info['pred']=prediction
            # Pay for every intermediate move. No acceptance oracle.
            s.move(prediction)
        while True:
            p=s.p
            for k in range(3):
                direction=sign(prediction[k]-s.p[k]) or sign(prediction[k]) or 1
                s.line(k,direction)
            if p==s.p:
                s.finish()
                return ('peak' if p==s.p else 'retreat')+('_checked' if s.checked() else '_unchecked')
    except End:
        s.finish()
        return 'reserve_checked' if s.checked() else 'reserve_unchecked'

