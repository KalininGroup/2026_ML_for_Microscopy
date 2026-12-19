import numpy as np,json,csv,sys,hashlib
from pathlib import Path
from scipy.ndimage import map_coordinates,maximum_filter,gaussian_filter
from scipy.optimize import least_squares
from scipy.fft import rfft2,irfft2,fft2,ifft2,fftshift
from scipy.spatial import cKDTree
from skimage.metrics import structural_similarity
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
from forward_model_jarvis import render_A
from forward_model_independent import *
scales=[.025,.05,.075,.10,.15,.20]
def get(s):
 return json.load(open('samples/'+str(s)+'.json')),np.array(Image.open('samples/'+str(s)+'.png'),float)
def ac(img):
 a=img-img.mean();x=irfft2(abs(rfft2(a,(512,512)))**2)
 ii=np.pad((a*a).cumsum(0).cumsum(1),((1,0),(1,0)))
 y,z=np.ogrid[-200:201,-200:201]
 def en(y,x):
  t=y.clip(0);b=(256+y).clip(max=256);l=x.clip(0);r=(256+x).clip(max=256)
  return ii[b,r]+ii[t,l]-ii[b,l]-ii[t,r]
 return x[y,z]/np.sqrt(np.maximum(1e-12,en(y,z)*en(-y,-z)))
def peaks(x,k=18,rad=3,exclude=0):
 center=np.array(x.shape)//2;y=np.argwhere(maximum_filter(x,rad)==x)
 y=y[np.linalg.norm(y-center,axis=1)>exclude];i=np.argsort(-x[tuple(y.T)])[:k]
 return y[i],x[tuple(y[i].T)]
def spec(img):
 h=np.hanning(256);return abs(fftshift(fft2((img-img.mean())*h[None]*h[:,None])))
def motif(o,n=96,sigma=.5,p=1.7):
 L,P,Z=geometry(o);v=P@np.linalg.inv(L)
 f=np.fft.fftfreq(n)*n;K=np.stack(np.meshgrid(f,f,indexing='ij'),axis=-1)
 g=K@np.linalg.inv(L).T
 transfer=np.exp(-2*np.pi**2*sigma**2*(g*g).sum(2))
 # analytic periodic Gaussian series used only for subpixel registration
 phase=np.exp(-2j*np.pi*f[:,None]*v[:,0])@((Z**p)[:,None]*np.exp(-2j*np.pi*v[:,1,None]*f))
 return ifft2(phase*transfer).real
def xy(stride):
 return (np.mgrid[1:256:stride,1:256:stride].reshape(2,-1).T-127.5)
def fit_gain(a,b):
 x=a-a.mean();z=b-b.mean();v=(x*x).sum();u=(z*z).sum();cross=(x*z).sum()
 gain=max(0,cross/max(u,1e-15));return gain,a.mean()-gain*b.mean(),cross/np.sqrt(max(1e-18,u*v))
def axes(A,L,s):
 ang=np.arange(360);t=np.radians(ang);co=np.cos(t);si=np.sin(t)
 for ref in (False,True):
  U=L@rotation(0,ref);r,c=U.T
  y=np.rint((r[:,None]*co+c[:,None]*si)/s).astype(int);x=np.rint((-r[:,None]*si+c[:,None]*co)/s).astype(int)
  mask=(abs(y)<=200)&(abs(x)<=200)
  scores=np.where(mask,A[y.clip(-200,200)+200,x.clip(-200,200)+200],-.5).mean(0)
  idx=np.where(maximum_filter(scores,7,mode='wrap')==scores)[0]
  for a in np.unique(np.r_[idx[np.argsort(-scores[idx])[:10]],0,90,180,270]):
   yield int(a),ref
def initial(img,A,L,s,T):
 n=len(T);x=xy(3);v=img[1::3,1::3].ravel();v=v-v.mean();TT=np.conj(rfft2(T));TT2=np.conj(rfft2(T*T));best=(-2,None)
 for angle,ref in axes(A,L,s):
  B=L@rotation(angle,ref)
  idx=np.rint(x@(np.linalg.inv(B)*(s*n))).astype(int)%n;ind=idx[:,0]*n+idx[:,1]
  wt=rfft2(np.bincount(ind,minlength=n*n).reshape(n,n));F=rfft2(np.bincount(ind,v,minlength=n*n).reshape(n,n))
  cov=irfft2(F*TT);norm=irfft2(wt*TT2)-irfft2(wt*TT)**2/len(x)
  score=cov/np.sqrt(np.maximum(norm,1e-10)*(v@v));k=np.unravel_index(score.argmax(),score.shape)
  if score[k]>best[0]:best=(score[k],(angle,ref,np.array(k)/n))
 return best
def refine(img,L,T,s,init,free=True):
 angle,ref,off=init;x=xy(4);v=img[1::4,1::4].ravel();v=(v-v.mean())/v.std()
 def unpack(q):return s*(1+q[3]) if free else s,angle+q[2],ref,off+q[:2]
 def residual(q):
  scale,ang,mir,d=unpack(q);uv=x@(np.linalg.inv(L@rotation(ang,mir))*scale)-d
  z=map_coordinates(T,uv.T*len(T),order=1,mode='grid-wrap')
  return (z-z.mean())/max(1e-10,z.std())-v
 lim=np.array([.18,.18,2.5,.095] if free else [.18,.18,2.5])
 opt=least_squares(residual,np.zeros(len(lim)),bounds=(-lim,lim),max_nfev=14,ftol=1e-6)
 return unpack(opt.x)
def compare(img,b):
 a,h,r=fit_gain(img,b);z=b*a+h;d=img-z
 return dict(gain=a,bg=h,pearson=r,rmse=np.sqrt(np.mean(d*d)),mae=np.mean(abs(d)),nrmse=np.sqrt(np.mean(d*d))/np.ptp(img),ssim=structural_similarity(img,z,data_range=255))
def closest(x,y,w):
 if min(len(x),len(y))==0:return np.nan
 return np.average(cKDTree(y).query(x)[0],weights=np.maximum(w,1e-9))
def diagn(img,b,A,F,L,par):
 scale,ang,mir,off=par;B=L@rotation(ang,mir)/scale;R=compare(img,b)
 G=spec(b);C=ac(b)
 def norm(x):return x/max(1e-12,np.linalg.norm(x))
 R['fft_error']=np.linalg.norm(norm(F)-norm(G))
 for name,x,y,c,r,k in [('fft',F,G,128,3,1.6),('acf',A,C,200,11,12)]:
  u,w=peaks(x,16,r,k);v,h=peaks(y,16,r,k)
  R[name+'_peak_error']=.5*(closest(u,v,w)+closest(v,u,h))
  R[name+'_top_observed']=json.dumps((u[:4]-c).tolist());R[name+'_top_sim']=json.dumps((v[:4]-c).tolist())
 freq=np.hypot(*np.ogrid[-128:128,-128:128])/256
 for name,z in [('obs',F),('sim',G)]:R['rms_freq_'+name]=np.sqrt(np.sum((freq*z)**2)/np.sum(z*z))
 def spots(q):
  h=gaussian_filter(q,1.7);u,w=peaks(h,500,9,-1);mask=(w>h.min()+.18*np.ptp(h))&(u.min(1)>5)&(u.max(1)<250)
  return u[mask],w[mask]
 u,w=spots(img);v,h=spots(b);R['visible_peak_error_px']=.5*(closest(u,v,w)+closest(v,u,h));R['observed_spots']=len(u);R['sim_spots']=len(v)
 for j,key in enumerate('ab'):
  t=B[j];R[key+'_px']=np.linalg.norm(t)
  for f,label in [(1,'full'),(.5,'half'),(2,'double')]:
   R[key+'_'+label+'_acf']=map_coordinates(A,(200+f*t)[:,None],order=1,cval=np.nan)[0]
 return R
def save_images(s,images):
 out={}
 for k,z in images.items():
  norm,u=encode(z);out[k+'_raw']=z.astype('f4');out[k+'_normalized']=norm.astype('f4');out[k+'_u8']=u
 np.savez_compressed('simulations/'+str(s)+'.npz',**out)
def run(row):
 s=row['sid'];o,img=get(s);A=ac(img);L=geometry(o)[0];T=motif(o);F=spec(img);rows=[];pre=[]
 for sc in scales:
  score,init=initial(img,A,L,sc,T);par=refine(img,L,T,sc,init,False)
  b=render(o,*par);d=diagn(img,b,A,F,L,par)
  pre.append((d['pearson'],sc,par));rows.append(dict(sid=s,scale=sc,angle=par[1],mirror=par[2],du=par[3][0],dv=par[3][1],**d))
 pre.sort(reverse=True);opts=[]
 for _,sc,par in pre[:2]:
  q=refine(img,L,T,sc,par[1:]);b=render(o,*q);opts.append((compare(img,b)['pearson'],q,sc))
 opts.sort(key=lambda t:-t[0]);_,q,basin=opts[0];scale,ang,mir,off=q;B=render(o,*q)
 a=render_A(o,*q);bc=render(o,*q,match=True,eps=.6,ratio=.5)
 ag=render_A(o,*q,ratio=0,eps=2.1);bg=render(o,*q,match=True,eps=2.1)
 un=render(o,scale);au=render_A(o,scale)
 save_images(s,dict(A=a,B=B,A_initial=au,B_initial=un,A_gaussian=ag,B_matched=bc,B_gaussian_control=bg))
 d=diagn(img,B,A,F,L,q)
 res=dict(sid=s,formula=row['formula'],group='low' if int(row['peak'])<100 else 'normal',overlap=row['overlap'],best_discrete=pre[0][1],second_discrete=pre[1][1],r_discrete=pre[0][0],r_second=pre[1][0],refined_scale=scale,basin=basin,second_refined=opts[1][1][0],second_refined_r=opts[1][0],angle=ang,mirror=mir,du=off[0],dv=off[1],**d)
 for k,x in [('A',a),('Bmatched',bc),('Agauss',ag),('Bgauss',bg)]:
  for col,val in compare(img,x).items():res[k+'_'+col]=val
 for k,x,y in [('mixed',a,bc),('gauss',ag,bg)]:
  res[k+'_relative_L2']=np.linalg.norm(x-y)/np.linalg.norm(y);res[k+'_raw_corr']=fit_gain(x,y)[2]
 for t in rows:t['rank']=1+[a[1] for a in pre].index(t['scale'])
 return rows,res
def save(file,rows):
 with open(file,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
 assert hashlib.sha256(Path('calibration_samples.csv').read_bytes()).hexdigest()==Path('samples.lock').read_text().split()[0]
 samples=list(csv.DictReader(open('calibration_samples.csv')));out=[];scores=[]
 with ProcessPoolExecutor(5) as pool:
  for i,(rr,res) in enumerate(pool.map(run,samples)):
   out.extend(rr);scores.append(res);print(i,res['sid'],round(res['refined_scale'],6),round(res['pearson'],4),round(res['A_pearson'],4),flush=True)
 save('discrete_scale_metrics.csv',out);save('pixel_scale_calibration.csv',scores)
