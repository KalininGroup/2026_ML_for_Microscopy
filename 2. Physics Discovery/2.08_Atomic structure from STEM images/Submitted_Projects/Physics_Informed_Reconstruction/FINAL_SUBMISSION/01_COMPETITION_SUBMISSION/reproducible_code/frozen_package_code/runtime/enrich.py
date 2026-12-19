from paths import *
import numpy as np,pandas as pd,re,itertools,os
from PIL import Image
from scipy.fft import rfft2,irfft2
from scipy.ndimage import gaussian_filter
sys.path.insert(0,str(R.resolve()))
cwd=Path.cwd();os.chdir(R.resolve())
from joint_candidate_generator import foldimg,imagefit,E,N
os.chdir(cwd)
from functools import lru_cache
from collections import defaultdict,Counter
info=dict(mae='Mean absolute residual on folded grid',pearson='Folded Pearson correlation',ssim='Periodic Gaussian-window SSIM, sigma 1.5, range 255',fft_error='Relative magnitude spectrum L2, centered rFFT',residual_ac='Mean one-grid lag residual autocorrelation on both axes',strong='MAE in upper decile of predicted brightness',weak='MAE between predicted brightness quantiles 0.5 and 0.8, region proxy',Z_min='minimum atomic number',Z_max='maximum atomic number',radius_span='range of elemental covalent radii',contrast='min/max projected weight with distinct species Z^1.8',mixed='columns with multiple species',max_mult='largest training template orbit multiplicity',seed_area='area divided by area ratio',h_shift='absolute thickness change from template scaling',z_spread='standard deviation of candidate z in angstrom',wp_freq='fold-local count of Wyckoff prototype',projection_count='equal rounded projected pair distances and normalized weights at same lattice, fingerprint proxy')
@lru_cache(None)
def prior(f):
 import pickle
 a=pickle.load(open(R/f'models/f{f}.pkl','rb'));w=Counter();m={}
 for t in a['templates']:
  e=t['e'];w[e['L2']]+=t['n'];m[t['gid']]=max([len(o['sites']) if 'sites' in o else 0 for o in e['orbits']]+[0])
 return w,m
def calc(im,rows,f):
 i=rows[0]['sample_id'];el=re.findall('[A-Z][a-z]?',rows[0]['formula']);z,r=np.array([E[k] for k in el]).T
 by=defaultdict(list);cnt=Counter();out=[];wp,m=prior(f)
 for t in rows:by[t['l']].append(t)
 for l,ts in by.items():
  L=np.array(ts[0]['L']);cache=foldimg(im,L);F,K,var,ss=cache
  arr=[(np.array(t['uv']),(np.array(t['Y'])>0)@z**1.8) for t in ts]
  shift=imagefit(cache,arr)[1];a=np.zeros((len(ts),N,N))
  for j,(u,w) in enumerate(arr):
   v=((u+shift[j])%1)*N;b=v.astype(int);p=v-b
   for h,k in itertools.product([0,1],repeat=2):np.add.at(a[j],((b[:,0]+h)%N,(b[:,1]+k)%N),w*(1-abs(p[:,0]-h))*(1-abs(p[:,1]-k)))
  D=rfft2(a)*K;D[:,0,0]=0;sim=irfft2(D);y=irfft2(F)
  avg=lambda t:t.mean((1,2));den=avg(sim**2).clip(1e-12);cov=avg(sim*y);pred=sim*(cov.clip(0)/den)[:,None,None]
  err=y-pred;ab=abs(err);ac=avg(err*(np.roll(err,1,1)+np.roll(err,1,2))*.5)/avg(err**2).clip(1e-12)
  fft=np.linalg.norm(abs(rfft2(pred))-abs(F),axis=(1,2))/max(np.linalg.norm(F),1e-9)
  smooth=lambda x:gaussian_filter(x,(0,1.5,1.5),mode='wrap')
  X=pred+im.mean();Y=y[None]+im.mean();u=smooth(X);v=smooth(Y)
  simscore=avg((2*u*v+2.55**2)*(2*(smooth(X*Y)-u*v)+7.65**2)/((u*u+v*v+2.55**2)*(smooth(X*X)-u*u+smooth(Y*Y)-v*v+7.65**2)))
  for j,t in enumerate(ts):
   x,w=arr[j];dif=x[:,None]-x;dist=np.linalg.norm((dif-np.rint(dif))@L,axis=2)
   sig=(l,tuple(sorted(zip(np.round(w/w.max(),3),map(tuple,np.round(np.sort(dist),2))))));cnt[sig]+=1
   lo,mid,hi=np.quantile(pred[j],[.5,.8,.9]);mask=(pred[j]>=lo)&(pred[j]<=mid)
   mult=m.get(t.get("gp"))
   out.append([i,t['candidate_id'],ab[j].mean(),cov[j]/np.sqrt(max(var,1e-10)*den[j]),simscore[j],fft[j],ac[j],ab[j][pred[j]>=hi].mean(),ab[j][mask].mean() if mask.any() else None,z.min(),z.max(),np.ptp(r),w.min()/w.max(),((np.array(t['Y'])>0).sum(1)>1).sum(),mult,None,abs(t['h']-t['h0']) if 'h' in t else None,np.std(t['z']) if 'z' in t else None,wp.get(t.get('wp')),sig])
 for a in out:a[-1]=cnt[a[-1]]
 return out
if __name__=='__main__':
 val=len(sys.argv)>1
 src=A/'validation/validation_candidate_structures.jsonl.gz' if val else D[7]/'training_structures.jsonl.gz'
 dst=Path('02_feature_engineering')/('validation' if val else 'train')
 meta=pd.read_csv(R/'split.csv').set_index('sample_id');out=[]
 for j,(i,rows) in enumerate(itertools.groupby(map(json.loads,gzip.open(src)),lambda r:r['sample_id'])):
  assert meta.loc[i,'split'] in (['validation','val'] if val else ['train'])
  im=np.array(Image.open(next(H.glob('02*/images'))/f'{i}.png'),float);out.extend(calc(im,list(rows),3 if val else 0))
  if j%50==0:print(j,flush=True)
 pd.DataFrame(out,columns=['sample_id','candidate_id',*info]).drop(columns=['seed_area']).to_parquet(dst.with_suffix('.parquet'),index=False)
