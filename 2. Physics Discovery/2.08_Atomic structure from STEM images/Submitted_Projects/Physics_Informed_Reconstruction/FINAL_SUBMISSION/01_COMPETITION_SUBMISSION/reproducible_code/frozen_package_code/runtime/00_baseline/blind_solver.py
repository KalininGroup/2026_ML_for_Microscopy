from imaging import *
import itertools
def reduce2(L):
 a,b=L.copy()
 for _ in range(10):
  if norm(a)>norm(b):a,b=b,a
  k=round(b@a/(a@a))
  if not k:break
  b=b-k*a
 return np.array([a,b if a@b<=0 else -b])
def lattices(im,spots):
 A=ac(im);sp=spec(im);p=np.argwhere((maximum(sp,3)==sp)&(sp>.035*sp.max()));q=sp[tuple(p.T)];freq=(p-128)/256
 def corr(B):return sample(A,B.T+200,order=1,mode='constant').mean()
 a=np.argwhere((maximum(A,13)==A)&(A>.34))-200;a=a[(norm(a)>23)&(a[:,0]>=0)&(norm(a)<190)]
 v=[]
 for b in a:
  off=[]
  for k in np.eye(2,dtype=int):
   l,m,r=A[tuple((200+b+np.arange(-1,2)[:,None]*k).T)];off.append(np.clip(.5*(l-r)/(l+r-2*m-1e-9),-.5,.5))
  v.append(b+off)
 v=sorted(v,key=lambda u:-corr(u[None])+.00045*norm(u))[:15]
 seeds=[np.array([b,c]) for b,c in itertools.combinations(v,2)]
 for b,c in itertools.combinations(freq[np.argsort(-q)[:10]],2):
  if abs(np.linalg.det([b,c]))>1/22000:seeds.append(np.linalg.inv([b,c]).T)
 if not seeds:seeds=[np.eye(2)*80]
 def quality(B):
  ft=np.average(np.cos(2*np.pi*freq@B.T).mean(1),weights=q) if q.sum() else 0
  d=0
  if len(spots)>1:
   u=spots@np.linalg.inv(B);dx=norm(wrap(u[:,None]-u)@B);np.fill_diagonal(dx,1e4);d=np.mean(dx.min(1)<3)
  cr=corr(B);return cr+.09*ft+.04*d-.00032*norm(B).sum(),cr,ft,d
 opts=[]
 def push(B):
  if abs(np.linalg.det(B))<980:return
  B=reduce2(B)
  if min(norm(B))<22 or norm(B).max()>198:return
  if any(abs(wrap(B@inv)).max()<.026 and abs(abs(np.linalg.det(B@inv))-1)<.06 for _,_,inv in opts):return
  opts.append((quality(B),B,np.linalg.inv(B)))
 for B in seeds:push(B)
 if not opts:push(np.eye(2)*80)
 for _,B,_ in sorted(opts,key=lambda x:-x[0][0])[:4]:
  for M in [[[1,0],[0,2]],[[2,0],[0,1]],[[1,1],[-1,1]],[[2,0],[0,2]],[[1,1],[-1,2]],[[1,0],[0,3]],[[3,0],[0,1]]]:
   push(M@B);push(np.linalg.inv(M)@B)
 return sorted(opts,key=lambda x:-x[0][0])[:10]
def groups(L):
 I=np.eye(2);yield 'p1',I[None],np.zeros((1,2));yield 'p2',np.array([I,-I]),np.zeros((2,2))
 a,b=norm(L);co=L[0]@L[1]/(a*b)
 if abs(co)<.024:
  R=np.diag([1,-1])
  for r in [R,-R]:
   yield 'pm',np.array([I,r]),np.zeros((2,2))
   yield 'pg',np.array([I,r]),np.array([[0,0],(1+np.diag(r))*.25])
  yield 'pmm',np.array([I,-I,R,-R]),np.zeros((4,2))
 if abs(a/b-1)<.028:
  F=I[::-1]
  if abs(co)>.024:
   yield 'cm',np.array([I,F]),np.zeros((2,2));yield 'cmm',np.array([I,-I,F,-F]),np.zeros((4,2))
  if abs(co)<.024 or abs(co+.5)<.028:
   k=4 if abs(co)<.024 else 6;A=np.array([[1 if k==6 else 0,-1],[1,0]])
   R=np.array([np.linalg.matrix_power(A,j) for j in range(k)])
   yield 'p'+str(k),R,np.zeros((k,2));yield 'p'+str(k)+'m',np.vstack([R,R@F]),np.zeros((2*k,2))
   if k==6:
    yield 'p3',R[::2],np.zeros((3,2))
    for j,name in enumerate(['p31m','p3m1']):yield name,np.vstack([R[::2],R[j::2]@F]),np.zeros((6,2))
def refine(c,z,events):
 trial=[]
 for name,R,t in groups(c.L):
  t=align(c.y,R,t);sy=avg(c.y,R,t);err=rms(c.y-sy);trial.append((err-.20*np.log(len(R)),name,R,t,err))
 trial.sort(key=lambda e:e[0]);best=None
 for _,name,R,t,err in trial[:2]+[v for v in trial[2:] if v[1]=='p1']:
  az=avg(z,R,t);u=maxes(az,c.L,.078);g=orbits(u,c.L,R,t)
  if sum(len(o[2]) for o in g)>18:continue
  fit=c.fit(u,4,g)
  def cost(g,f):return rms(c.y-f[2])+.20*len(g)+.055*len(f[0])
  loss=cost(g,fit)+.15*err
  if best is None or loss<best[0]:best=loss,name,R,t,fit,g,az
 _,name,R,t,fit,g,az=best
 def halves(gg):
  return [rms(y-c.fit(None,0,gg,y)[2]) for y in (c.a,c.b)]
 for step in range(3):
  residual=avg(c.y-fit[2],R,t);cand=maxes(residual,c.L,.38);tests=[]
  for q in cand:
   if norm(wrap(fit[0]-q)@c.L).min()>.45 and look(residual,q[None])[0]>3:
    tests.append(('add',g+orbits([q],c.L,R,t)));break
  if len(g)>1:
   j=fit[1][np.cumsum([0]+[len(h[2]) for h in g[:-1]])].argmin();tests.append(('drop',g[:j]+g[j+1:]))
   x=np.array([h[0] for h in g]);d=norm(wrap(x[:,None]-x)@c.L)+np.eye(len(x))*99
   if d.min()<.7:
    j,k=np.unravel_index(d.argmin(),d.shape);tests.append(('merge',[o for i,o in enumerate(g) if i not in (j,k)]+orbits([x[j]+.5*wrap(x[k]-x[j])],c.L,R,t)))
  changed=False
  for act,gg in tests:
   if sum(len(o[2]) for o in gg)>18:continue
   # Fit coordinates in upper region only, re-estimate only intensities below
   def hold(h):
    p,w,y=c.fit(None,4,h,c.a);new=[];j=0
    for q,F,r,v in h:
     new.append((p[j],F,r,v));j+=len(r)
    return rms(c.a-y),rms(c.b-c.fit(None,0,new,c.b)[2])
   f=c.fit(None,5,gg);old=hold(g);new=hold(gg);delta=cost(gg,f)-cost(g,fit)
   ok=delta<-.03 and new[1]-old[1]<(.08 if act!='add' else -.04) and (act!='add' or new[0]<old[0])
   events.append([step,act,len(fit[0]),len(f[0]),*old,*new,delta,bool(ok)])
   if ok:g=gg;fit=f;changed=True;break
  if not changed:break
 return fit,name,[(v[1],v[4]) for v in trial],R,t,g,az
