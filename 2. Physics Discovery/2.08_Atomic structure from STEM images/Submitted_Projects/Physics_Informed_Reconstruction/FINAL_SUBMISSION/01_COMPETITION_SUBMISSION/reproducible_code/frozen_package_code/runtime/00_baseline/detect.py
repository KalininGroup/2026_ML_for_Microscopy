import numpy as np,csv,json,sys,hashlib
from PIL import Image
from scipy.ndimage import gaussian_filter,gaussian_laplace,maximum_filter
from scipy.fft import rfft2,irfft2
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import fclusterdata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
def periods(im):
 a=im-im.mean();ac=irfft2(abs(rfft2(a,(512,512)))**2)
 ii=np.pad(np.cumsum(np.cumsum(a*a,0),1),((1,0),(1,0)))
 def norm(y,x):
  l=x.clip(0);r=(256+x).clip(max=256);t=y.clip(0);b=(256+y).clip(max=256)
  return ii[b,r]+ii[t,l]-ii[b,l]-ii[t,r]
 y,x=np.ogrid[-190:191,-190:191]
 sim=ac[y,x]/np.sqrt(np.maximum(1,norm(y,x)*norm(-y,-x)))
 rc=np.argwhere((maximum_filter(sim,13)==sim)&(sim>.65)&(x*x+y*y>20**2)&((y>0)|((y==0)&(x>0))))
 if len(rc)<2:return None,0.
 score=sim[tuple(rc.T)];v=rc[:,::-1]-190;l=np.linalg.norm(v,axis=1)
 i,j=np.triu_indices(len(v),1);det=np.abs(v[i,0]*v[j,1]-v[i,1]*v[j,0]);s=np.minimum(score[i],score[j])
 ok=(det>.49*l[i]*l[j])&(s>max(.65,score.max()-.14))
 if not ok.any():return None,0.
 idx=np.where(ok,(l[i]+l[j])/s**2,np.inf).argmin()
 B=v[[i[idx],j[idx]]].astype(float)
 if np.linalg.det(B)<0:B[1]*=-1
 return B,float(s[idx])
dy,dx=np.mgrid[-8:9,-8:9];ok=dx**2+dy**2<=64;dx=dx[ok];dy=dy[ok]
X=np.array([np.ones(len(dx)),dx,dy,dx**2,dx*dy,dy**2]).T
def analyze(im):
 B,score=periods(im);sm=gaussian_filter(im,1.65);log=-gaussian_laplace(sm,3.5)*3.5**2
 y,x=np.where((maximum_filter(sm,11)==sm)&(sm>np.percentile(sm,5)+max(12,.065*np.ptp(sm)))&(log>max(2,.035*log.max())))
 v=(x>=8)&(x<248)&(y>=8)&(y<248);x=x[v];y=y[v]
 if not len(x):return B,score,[],[]
 patch=im[y[:,None]+dy,x[:,None]+dx];bg=np.percentile(im,4);raw=im[y,x];net=patch-bg
 # weighted least squares on log(I-bg) for a full 2-D Gaussian
 wt=np.maximum(net,0)**2;A=X.T[None,:,:]*wt[:,None,:]
 b=np.linalg.solve(A@X+np.eye(6)*1e-7,A@np.log(np.maximum(1,net))[:,:,None])[:,:,0]
 H=np.array([[-2*b[:,3],-b[:,4]],[-b[:,4],-2*b[:,5]]]).transpose(2,0,1)
 eig=np.linalg.eigvalsh(H);delta=np.linalg.pinv(H)@b[:,1:3,None];delta=delta[:,:,0]
 fit=(eig[:,0]>.001)&(eig[:,1]<1)&(np.linalg.norm(delta,axis=1)<4)
 w=np.where(fit[:,None],1/np.sqrt(eig.clip(.0001)),np.nan)
 pos=np.column_stack([x,y])+np.where(fit[:,None],delta,0)
 amp=np.where(fit,np.exp((b[:,0]+.5*(delta*b[:,1:3]).sum(1)).clip(-10,9)),np.nan)
 dist=cdist(pos,pos);np.fill_diagonal(dist,np.inf);near=dist.min(1);cnt=(dist<=1.22*near[:,None]).sum(1)
 integ=net.sum(1);clusters=np.full(len(x),-1);out=[]
 if B is not None:
  uv=(pos@np.linalg.inv(B))%1
  def metric(a,b):return np.linalg.norm(((a-b+.5)%1-.5)@B)
  groups=fclusterdata(uv,4.5,metric=metric,method='complete',criterion='distance') if len(x)>1 else [1]
  for k in sorted(set(groups)):
   ix=np.where(np.array(groups)==k)[0]
   if len(ix)<2:continue
   f=uv[ix];center=(f[0]+((f-f[0]+.5)%1-.5).mean(0))%1
   clusters[ix]=len(out);out.append([*center,np.median(raw[ix]-bg),np.median(integ[ix]),len(ix)])
 rows=list(zip(range(len(x)),*pos.T,raw,np.repeat(bg,len(x)),raw-bg,integ,amp,*w.T,w[:,0]/w[:,1],fit,near,cnt,log[y,x],clusters))
 return B,score,rows,out
