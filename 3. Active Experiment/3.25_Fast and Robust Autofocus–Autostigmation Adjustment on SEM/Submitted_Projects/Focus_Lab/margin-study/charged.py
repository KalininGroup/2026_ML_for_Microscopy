"""Wrap two upstream classical controllers for simulator rather than query-only charges."""
from policy import *
from baselines.methods import METHODS
from baselines.episode import run_episode
class Camera:
 def __init__(self,ep,t):
  self.ep=ep;self.t=t;self.pos=ep.pos;self.unread=True
 def value(self,name,p):
  e=self.ep
  if not (self.unread and p==(0,0,0)):e.go(p)
  self.unread=False
  return self.t[name][tuple(i+e.h+2 for i in e.at(p))]
 def move(self,p):
  p=tuple(p)
  if p!=self.ep.pos:self.ep.go(p)
  self.pos=p
  return p
def adapter(ep,table,name,params):
 obj=Camera(ep,table)
 ans=METHODS[name]['fn'](obj,params,None)
 if tuple(ans)!=ep.pos:ep.go(tuple(ans))
 return 'explicit'
def native(table,v,h,start,cap,name,params):
 r=run_episode(METHODS[name]['fn'],params,v,table,tuple(k+h for k in start),cap,None)
 return [*(q-h for q in r.final),r.frames,r.frames,{'success':'explicit','wrong_stop':'explicit','truncated':'truncated','left_area':'exit'}[r.outcome],-1,-1,-1,-1,-1,-1,r.distinct]
