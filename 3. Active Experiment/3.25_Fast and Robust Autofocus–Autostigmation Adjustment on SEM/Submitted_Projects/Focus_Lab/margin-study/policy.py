"""Default-margin controller: relative requests only. Scores are functions of one observed frame."""
import numpy as np
class AreaExit(Exception):pass
class Limit(Exception):pass
class Replay:
 def __init__(self,start,h,cap,values,actions):
  self.origin=start;self.pos=(0,0,0);self.h=h;self.cap=cap;self.n=1
  self.values=values;self.actions=actions;self.seen={self.pos};self.rim=0;self.travel=0;self.unique=1
 def at(self,x):
  a,b,c=self.origin
  return a+x[0],b+x[1],c+x[2]
 def go(self,x):
  if self.n>=self.cap:raise Limit()
  self.travel+=abs(x[0]-self.pos[0])+abs(x[1]-self.pos[1])+abs(x[2]-self.pos[2])
  self.n+=1;self.pos=x
  a,b,c=self.at(x)
  d=max(abs(a),abs(b),abs(c))
  if d>self.h+2:raise AreaExit()
  self.rim+=int(d>self.h)
  self.seen.add(x)
 def val(self):return self.values[self.at(self.pos)]
 def jump(self,origin):return self.actions[self.at(origin)]
def displace(p,j,k):
 q=list(p);q[j]+=k;return tuple(q)
def policy(ep,mode,steps=(1,),random=None):
 if mode=='stay':return 'static'
 if mode=='corners':
  ep.go((-20,-20,-20));p=ep.pos;ep.go((20,20,20))
  ep.go(tuple((i+j)//2 for i,j in zip(p,ep.pos)));return 'midpoint'
 if mode in ('learn','random','probe','jump'):
  for u in range(2):
   orig=ep.pos
   ep.go(displace(orig,0,-1));ep.go(displace(orig,0,1))
   move=ep.jump(orig) if mode in ('learn','jump') else (random[u] if mode=='random' else (0,0,0))
   ep.go(tuple(i+j for i,j in zip(orig,move)))
   if not any(move)and mode!='probe':break
  if mode=='jump':return 'jump'
 for inc in steps:
  changed=True
  while changed:
   changed=False
   for j in range(3):
    if ep.cap-ep.n<4:return 'guard'
    start=ep.pos;best=ep.val();dest=0
    for v in [-inc,inc]:
     ep.go(displace(start,j,v));y=ep.val()
     if y>best:best=y;dest=v
    if dest!=inc:ep.go(displace(start,j,dest))
    changed=changed or dest!=0
 return 'fixed'
def simulate(ep,*args):
 try:reason=policy(ep,*args)
 except AreaExit:reason='exit'
 except Limit:reason='truncated'
 return reason
def describe(grid,reg):
 from learn import pair
 h=int(grid['h']);x=grid['x'];m=h+2
 score=np.logaddexp(x[...,0::4],x[...,1::4])
 vecs=reg.predict(pair(x[:-2].reshape(-1,16),x[2:].reshape(-1,16)))
 actions=(-np.rint(vecs).astype(int).clip(-3,3)).reshape(len(x)-2,len(x),len(x),3)
 scores={}
 for name,v in [('raw',np.exp(x[...,0])+np.exp(x[...,1])),('half',score[...,1]),('multi',score.mean(-1)),('blur',grid['blur'])]:
  scores[name]={tuple(z-m for z in idx):float(v[idx])for idx in np.ndindex(*v.shape)}
 jumps={(i-m+1,j-m,k-m):tuple(int(r)for r in actions[i,j,k])for i,j,k in np.ndindex(*actions.shape[:3])}
 return scores,jumps

