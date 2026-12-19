"""Image coordinate order (row,column). No structure input for deconvolution or blind inference."""
import numpy as np,time
from scipy.ndimage import gaussian_filter as smooth,maximum_filter as maximum,map_coordinates as sample
from scipy.fft import rfft2,irfft2,fft2,ifft2
from scipy.optimize import nnls,least_squares,minimize,minimize_scalar
from calibrate import ac,spec,axes,rotation
from pathlib import Path
import sys
from detect import analyze
S=.05;N=48;X=np.indices((256,256)).reshape(2,-1).T;Q=np.indices((N,N)).reshape(2,-1).T/N
def kernel(r):return np.where(r<=2,(np.exp(-.5*(r/.48)**2)+.5/(1+(r/.25)**2))/1.5,0)
def wrap(x):return x-x.round()
def rms(x):return np.mean(x*x)**.5
def norm(x):return np.linalg.norm(x,axis=-1)
def convs(im):
 y=np.pad(np.maximum(im-np.percentile(im,2),0),40,mode='reflect');u=np.fft.fftfreq(len(y))*len(y)*S
 k=kernel(np.hypot(u,u[:,None]));H=rfft2(k/k.sum())
 def blur(x):return irfft2(H*rfft2(x))
 def trim(x):return x[40:-40,40:-40].clip(0)
 yield 'local',smooth(im,1.65)
 yield 'Wiener',trim(irfft2(rfft2(y)*H/(abs(H)**2+.0015)))
 z=y+1
 for j in range(18):z*=blur(y/np.maximum(.001,blur(z)))
 yield 'RL',trim(z)
 for lam in [0,.009*y.max()]:
  z=t=y
  for j in range(35):
   v=(t+blur(y-blur(t))-lam).clip(0);t=v+j/(j+3)*(v-z);z=v
  yield ('sparse' if lam else 'NNLS'),trim(z)
def look(a,u):return sample(a,(u*N).T,order=1,mode='grid-wrap')
def orient(im,L):
 A=ac(im)
 def loss(a,m):
  b=L@rotation(a,m)/S;return -sample(A,b.T+200,order=1).mean()
 _,a,m=min((loss(a,m),a,m) for a,m in axes(A,L,S))
 theta=minimize_scalar(loss,bounds=(a-1.3,a+1.3),args=(m,),method='bounded').x
 return L@rotation(theta,m)
def maxes(y,L,thr=.07,count=None):
 z=smooth(y,.65,mode='wrap');j=np.flatnonzero((z==maximum(z,5,mode='wrap'))&(z>z.min()+thr*np.ptp(z)))
 ix=list(j[np.argsort(-z.ravel()[j])]);out=[]
 if count:ix.extend(np.argsort(-z.ravel()))
 for i in ix:
  q=Q[i]
  if out and norm(wrap(q-np.array(out))@L).min()<.48:continue
  dy=[]
  for k in range(2):
   a,b,c=look(z,q+np.arange(-1,2)[:,None]*np.eye(2)[k]/N);dy.append(np.clip(.5*(a-c)/(a+c-2*b-1e-10),-.5,.5))
  out.append((q+np.array(dy)/N)%1)
  if len(out)>=(count or 14):break
 return np.array(out or [Q[z.argmax()]])
class Cell:
 def __init__(self,im,L):
  self.im=im;self.L=L;self.x=X@(np.linalg.inv(L)*S);self.idx=np.rint(self.x*N).astype(int)%N;self.idx=self.idx@[N,1]
  self.y=self.fold(im);self.a=self.fold(im,0);self.b=self.fold(im,1)
  rad=np.ceil(2*norm(np.linalg.inv(L).T)+.5).astype(int);z=wrap(Q);k=0
  for i in range(-rad[0],rad[0]+1):
   for j in range(-rad[1],rad[1]+1):k=k+kernel(norm((z+[i,j])@L))
  self.K=k.reshape(N,N);self.fold_error=rms(look(self.y,self.x)-im.ravel())
 def fold(self,y,half=None):
  sl=[slice(None,32768),slice(32768,None),slice(None)][2 if half is None else half]
  def agg(x):return smooth(np.bincount(self.idx[sl],x,minlength=N*N).reshape(N,N),.66,mode='wrap')
  return agg(y.ravel()[sl])/agg(None).clip(1e-6)
 def design(self,u):
  return look(self.K,(Q[:,None]-u).reshape(-1,2)).reshape(len(Q),len(u))
 def fit(self,u,steps=0,groups=None,y=None):
  if y is None:y=self.y
  if groups is None:groups=[(q,np.eye(2),np.eye(2)[None],np.zeros((1,2))) for q in u]
  def unpack(x):
   return [(R@(q+F@d)+t)%1 for (q,F,R,t),d in zip(groups,x.reshape(-1,2))]
  def calc(x,final=False):
   sets=unpack(x);pos=np.vstack(sets);ns=list(map(len,sets));D=np.add.reduceat(self.design(pos),np.cumsum([0]+ns[:-1]),axis=1)
   w=nnls(D-D.mean(0),y.ravel()-y.mean())[0];a=D@w;a+=y.mean()-a.mean()
   if final:return pos,np.repeat(w,ns),a.reshape(N,N)
   return a-y.ravel()
  x=np.zeros(len(groups)*2)
  if steps:x=least_squares(calc,x,max_nfev=steps,ftol=2e-4,bounds=(-.105,.105)).x
  return calc(x,True)
 def render(self,fit):return look(fit[2],self.x).reshape(256,256)
def align(y,R,t):
 if len(R)==1:return t
 # translation origin by matching traces of the operation cross correlations
 C=[];D=np.eye(2)-R
 for r in R:
  v=look(y,Q@r.T).reshape(N,N);C.append(ifft2(fft2(v)*fft2(y).conj()).real)
 def loss(x):
  off=x@D.transpose(0,2,1)+t
  return -sum(look(c,(-off[i]@np.linalg.inv(R[i]).T).reshape(-1,2)) for i,c in enumerate(C))/y.size
 origins=np.indices((16,16)).reshape(2,-1).T/16
 def val(X):return -sum(look(c,(X@D[i].T+t[i])@np.linalg.inv(R[i]).T) for i,c in enumerate(C))/y.size
 a=origins[val(origins).argmin()];q=minimize(lambda x:val(x[None])[0],a,method='Powell',options={'maxiter':4,'xtol':.0002}).x
 return (D@q+t)%1
def avg(y,R,t):return np.mean([look(y,Q@a.T+b).reshape(N,N) for a,b in zip(R,t)],0)
def orbits(u,L,R,t,cut=.30):
 groups=[];used=[]
 for q in u:
  if used and norm(wrap(np.vstack(used)-q)@L).min()<cut:continue
  dr=wrap(R@q+t-q);sel=norm(dr@L)<cut
  A=(R[sel]-np.eye(2)).reshape(-1,2);inv=np.linalg.pinv(A);q=q-inv@dr[sel].ravel();F=np.eye(2)-inv@A
  pos=[];idx=[]
  for j,p in enumerate(R@q+t):
   if not pos or norm(wrap(np.array(pos)-p)@L).min()>.08:pos.append(p);idx.append(j)
  used.append(pos);groups.append((q,F,R[idx],t[idx]))
 return groups
def constrained(cell,z,R,t,steps=4):
 t=align(cell.y,R,t);ys=avg(z,R,t);u=maxes(ys,cell.L,.08);g=orbits(u,cell.L,R,t)
 if sum(len(r) for _,_,r,_ in g)>24:g=g[:1]
 return cell.fit(u,steps,g),ys,t,g
