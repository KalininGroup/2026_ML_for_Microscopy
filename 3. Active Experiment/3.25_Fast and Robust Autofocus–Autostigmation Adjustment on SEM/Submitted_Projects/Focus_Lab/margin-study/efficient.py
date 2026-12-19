"""Logged physical actions with cached comparisons and an explicitly charged final move."""
from policy import *
class Scope(Replay):
 def __init__(self,*args,rule='camera',trace=False):
  super().__init__(*args)
  self.rule=rule;self.moves=self.largest=self.reversals=self.lastz=self.charged=0
  self.path=[] if trace else None
  self.parity=1
 def price(self,x):
  if self.rule=='axes':return max(1,sum((abs(i-j)+1)//2 for i,j in zip(x,self.pos)))
  return 1
 def go(self,x):
  p=self.pos;dz=x[0]-p[0];dx=x[1]-p[1];dy=x[2]-p[2]
  units=max(1,(abs(dz)+1)//2+(abs(dx)+1)//2+(abs(dy)+1)//2)
  cost=units if self.rule=='axes'else 1
  if self.n+cost>self.cap:raise Limit()
  self.parity+=units;self.charged+=1
  self.n+=cost-1
  self.moves+=int(p!=x);self.largest=max(self.largest,abs(dz)+abs(dx)+abs(dy))
  if dz:
   self.reversals+=int(self.lastz*dz<0);self.lastz=dz
  if self.path is not None:self.path.append((dz,dx,dy))
  super().go(x)
 def receipt(self,reason):
  a,b,c=self.at(self.pos)
  return [a,b,c,self.n,self.charged+1,reason,self.rim,self.moves,self.travel,self.largest,self.reversals,self.parity,len(self.seen)]
COLS=['end_z','end_x','end_y','cost','images','stop','margin_frames','moves','travel','largest','reversals','axis_cost','unique']
def fast(ep,mode,steps=(1,),control=None):
 # A return to a physical setting always costs an image. An internal comparison is free.
 cur=ep.pos
 known={cur:ep.val()}
 def pay(x):
  ep.go(x)
  known[x]=ep.val()
 def finish(reason):
  if cur!=ep.pos:pay(cur)
  assert ep.pos==cur
  return reason
 if mode!='search':
  for k in range(2):
   # Record real probe images even on repeat visits, as in the paired controller.
   low=displace(cur,0,-1);high=displace(cur,0,1)
   if ep.n+ep.price(low)+2>ep.cap:return finish('guard')
   pay(low);pay(high)
   a=ep.jump(cur) if mode=='learn' else control[k]
   goal=tuple(i+j for i,j in zip(cur,a))
   if ep.n+ep.price(goal)>ep.cap:return finish('guard')
   pay(goal);cur=goal
   if not any(a) and mode!='probe':break
 # If a probe itself scored higher than the landing, keep the same landing rule in both arms.
 for inc in steps:
  changed=True
  while changed:
   changed=False
   for j in range(3):
    pivot=cur
    for v in [-inc,inc]:
     x=displace(pivot,j,v)
     if x not in known:
      ret=1 if ep.rule!='axes'else sum((abs(m-n)+1)//2 for m,n in zip(x,cur))
      if ep.n+ep.price(x)+ret>ep.cap:return finish('guard')
      pay(x)
     if known[x]>known[cur]:
      if ep.pos!=x and ep.n+ep.price(x)>ep.cap:return finish('guard')
      cur=x;changed=True
 return finish('fixed')
def flag_probe(ep):
 # Deliberately uses restricted metadata, only in the diagnostic arm.
 # Possible half widths 3, 4, 5 are public dataset design information.
 def outside(x):
  ep.go(x)
  return max(abs(q)for q in ep.at(x))>ep.h
 zero=(0,0,0)
 def edge(axis):
  for step in (2,4,6,8,10,12):
   if outside(displace(zero,axis,step)):
    return step-2 if outside(displace(zero,axis,step-1))else step-1
  raise AssertionError
 right=edge(0)
 for size in (7,9,11):
  if outside((right-size,0,0)):
   h=(size-1)//2;break
 goal=(right-h,edge(1)-h,edge(2)-h)
 ep.go(goal);return 'metadata'
def call(ep,fn,*args):
 try:reason=fn(ep,*args)
 except AreaExit:reason='exit'
 except Limit:reason='truncated'
 return ep.receipt(reason)

