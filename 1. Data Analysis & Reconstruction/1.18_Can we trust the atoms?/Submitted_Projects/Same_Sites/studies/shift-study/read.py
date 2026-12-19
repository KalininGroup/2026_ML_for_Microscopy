"""Paired, signed intervention. Fit by image only, reveal geometry at scoring time."""
from pathlib import Path
import numpy as np,sys,os,csv,json
from scipy import ndimage as ndi, special
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
wd=Path(__file__).resolve().parent
repo=Path(os.environ['ASROOT'])
out=Path(os.environ['STEM_SIM'])
sys.path.insert(0,str(repo/'pairs/evidence/Learned'))
import detector,starter_fast
# Define the subpixel phase in pixels, displacement in pm.
a=390.5
pixel=(15.625,21.763757545821197)
def analytic(u,v,d,axis):
 def spot(dx,dy,scale):
  x=((u-dx+.5)%1-.5)*a
  y=((v-dy+.5)%1-.5)*a
  return (1+(x*x+y*y)/scale**2)**(-2)
 return .03+spot(0.,0.,39)+.56*spot(.5+d*(axis==0)/a,.5+d*(axis==1)/a,34)
def fourier(tile,u,v):
 # Evaluate the periodic trigonometric interpolant at the actual detector samples.
 k=np.fft.fftfreq(32)*32
 def basis(t):
  m=np.exp(2j*np.pi*np.outer(t,k))
  m[:,16]=m[:,16].real
  return m
 return (basis(v[:,0])@(np.fft.fft2(tile)/tile.size)@basis(u[0]).T).real
def axis_check(scenes):
 Y,X=np.mgrid[-7:8,-7:8]
 def centre(im):
  w=im[9:24,9:24];w=np.maximum(w-np.median(w),0.)
  return np.array([np.sum(w*X),np.sum(w*Y)])/w.sum()
 for whole in (0,1):
  for j in (0,1):
   z=centre(scenes[20,j,whole,0,0])-centre(scenes[-20,j,whole,0,0])
   assert z[j]>0 and abs(z[1-j])<z[j],(whole,j,z)
 print('noise-free sign and axis gates passed',flush=True)
def gaussian(im):
 # Local maxima followed by isotropic Gaussian least squares.
 lo,hi=np.percentile(im,[1,99]);z=(im-lo)/max(1e-10,hi-lo)
 f=ndi.gaussian_filter(z,1.)
 y,x=np.nonzero((ndi.maximum_filter(f,11)==f)&(f>.08))
 ok=(x>=10)&(x<150)&(y>=10)&(y<150)
 x=x[ok];y=y[ok]
 if not len(x):return np.empty((0,2))
 yy,xx=np.mgrid[-4:5,-4:5]
 t=z[y[:,None,None]+yy,x[:,None,None]+xx].reshape(len(x),-1)
 xx=xx.ravel();yy=yy.ravel()
 # Vectorized Gauss-Newton. Damped and step-clipped. Same algorithm for each patch.
 dx=np.zeros(len(x));dy=dx.copy();width=dx+1.6;base=np.min(t,1);amp=np.max(t,1)-base
 for _ in range(12):
  X=xx[None,:]-dx[:,None];Y=yy[None,:]-dy[:,None];inv=1/width[:,None]**2
  r2=(X*X+Y*Y)*inv;g=np.exp(-.5*r2);signal=g*amp[:,None]
  J=np.stack((signal*X*inv,signal*Y*inv,g,signal*r2/width[:,None],np.ones_like(g)),axis=-1)
  diff=t-signal-base[:,None]
  jt=J.transpose(0,2,1);A=jt@J+1.e-5*np.eye(5)
  delta=np.linalg.solve(A,jt@diff[...,None])[...,0]
  dx+=np.clip(delta[:,0],-.45,.45);dy+=np.clip(delta[:,1],-.45,.45)
  amp=np.maximum(.01,amp+delta[:,2]);width=np.clip(width+delta[:,3],.5,4.0);base+=delta[:,4]
 ok=(amp>.1)&(width>.51)&(width<3.99)&(np.hypot(dx,dy)<2.9)
 return np.column_stack((x+dx,y+dy))[ok]
def detect(ims,net,dev):
 out=[]
 for sigma in [0.,1.]:
  prob=detector.maps(net,dev,ims,sigma)
  for i,im in enumerate(ims):
   if sigma==0:out.append({})
   out[i]['unet',int(sigma)]=detector.locate(prob[i])['xy']
   out[i]['starter',int(sigma)]=starter_fast.predict(im,sigma,4,.25)['xy']
   out[i]['fit',int(sigma)]=gaussian(ndi.gaussian_filter(im,sigma)if sigma else im)
 return out
def refs(d,axis,origin,pix):
 sites=np.array([[i+.5,j+.5]for i in range(-2,2)for j in range(-2,2)])
 pts=sites[:,None,:]+np.array([[0,0],[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])[None,:,:]
 pts[:,0,axis]+=d/a
 r=origin+pts*a/pix
 assert r.min()>=25 and r.max()<=134
 return r
def score(pts,ref,pix):
 if not len(pts):return np.full((16,2),np.nan)
 dist,ix=cKDTree(pts).query(ref)
 d=(pts[ix[:,0]]-pts[ix[:,1:]].mean(1))*pix
 d[np.any(dist>2.,axis=1)]=np.nan
 return d
def main():
 lock=json.loads((wd/'amendment.lock.json').read_bytes())
 from hashlib import sha256
 assert sha256(Path(__file__).read_bytes()).hexdigest()==lock['files']['read.py']
 net,dev=detector.detector(Path(os.environ['STEM_WEIGHTS']))
 scenes={}
 for p in sorted(out.glob('scene*.npz')):
  with np.load(p)as q:scenes[tuple(q['settings'])]=q['image']
 assert len(scenes)==64,len(scenes)
 axis_check(scenes)
 y,x=np.indices((160,160)); rows=[];zeros=[]; examples={}
 for condition,(whole,tilt,astig)in enumerate([(0,0,0),(0,-6,0),(0,6,0),(0,0,30),(1,0,0),(2,0,0)]):
  label=['Ti','minus6','plus6','astig','column','analytic'][condition]
  for axis in range(2):
   for j,pix in enumerate(pixel):
    for phase in range(4):
     rng=np.random.default_rng(1181600+phase+4*j+8*axis)
     origin=79.5+rng.uniform(-.5,.5,2)
     u,v=(x-origin[0])*pix/a,(y-origin[1])*pix/a
     ds=[0,-5,5,-10,10,-20,20]
     ideal=[]
     for d in ds:
      if whole==2:im=analytic(u,v,d,axis)
      else:
       key=(d,axis if d else 0,whole if d else 0,tilt,astig)
       im=fourier(scenes[key],u,v)
      ideal.append(np.maximum(0.,im)/im.max())
     for dose in [0,500,50]:
      U=rng.uniform(1.e-8,1-1.e-8,x.shape)
      if dose:
       from scipy.stats import poisson
       ims=[poisson.ppf(U,(im+.02)*dose)for im in ideal]
      else:ims=ideal
      detected=detect(ims,net,dev)
      if condition==0 and axis==0 and j==0 and phase==0 and dose==500:
       examples.update(images=np.array(ims),displacements=ds,reference=refs(10,axis,origin,pix),unet=detected[4]['unet',0],filtered=detected[4]['unet',1])
      meta=dict(scene=label,axis='xy'[axis],pixel=pix,phase=phase,peak=dose)
      for tag in ['unet','starter','fit']:
       reads={d:np.stack([score(pred[tag,k],refs(d,axis,origin,pix),pix) for k in range(2)])for d,pred in zip(ds,detected)}
       for k in range(2):
        zz=reads[0][k];ok=np.isfinite(zz[:,0])
        zeros.append(dict(**meta,method=tag,filter=k,n=ok.sum(),dx=np.mean(zz[ok,0])if ok.any()else '',dy=np.mean(zz[ok,1])if ok.any()else ''))
       for d in [5,10,20]:
        shift=(reads[d]-reads[-d])/(2*d)
        for cell in range(16):
         g=shift[:,cell,axis];ct=shift[:,cell,1-axis]
         rows.append(dict(**meta,method=tag,pm=d,cell=cell,raw=g[0],smooth=g[1],raw_cross=ct[0],smooth_cross=ct[1]))
  print(label,len(rows),flush=True)
 for fn,table in [('shifts',rows),('zero',zeros)]:
  with (out/(fn+'.csv')).open('w',newline='')as f:
   writer=csv.DictWriter(f,fieldnames=table[0]);writer.writeheader();writer.writerows(table)
 np.savez_compressed(out/'example.npz',**examples)
if __name__=='__main__':main()
