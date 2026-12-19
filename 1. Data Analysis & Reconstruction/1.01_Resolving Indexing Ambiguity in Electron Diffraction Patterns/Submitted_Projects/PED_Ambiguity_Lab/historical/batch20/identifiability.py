"""Optimistic metric-only separation after re-fitting the alternative rotation.
Noise-free paired HKLs, known common calibrated detector; no structure intensities."""
from evaluate import *
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import least_squares
def worker(i):
 r=profiles[i];q,p=raw_xy(r,'consensus');mo=calmodels[fold[i]];y=(q+features(q,p)@np.array(mo['theta']))@mat(mo['x']).T
 fs=pair(r,y,robust=True,double=True);res=[]
 for b in (0,1):
  R,o,*_=fs[b];lab=r['gs'][b]@R.T;truth=lab[:,:2];truth-=truth.mean(axis=0);g=r['gs'][1-b];g=g-g.mean(axis=0)
  seed=R@U.T if b==0 else R@U
  def fun(v):return ((g@(Rotation.from_rotvec(v).as_matrix()@seed).T)[:,:2]-truth).ravel()
  opt=least_squares(fun,np.zeros(3),max_nfev=80)
  gap=float(np.sqrt(np.mean(np.sum(fun(opt.x).reshape(-1,2)**2,axis=1))))
  res.append(gap)
 return dict(frame=i,n=len(y),rank=np.linalg.matrix_rank(r['h']-r['h'].mean(axis=0)),noise_free_gap_A_px=res[0],noise_free_gap_B_px=res[1],gap_min_px=min(res),observed_fit_rms_A_px=float(np.sqrt(np.mean(np.sum(fs[0][3]**2,axis=1)))),observed_fit_rms_B_px=float(np.sqrt(np.mean(np.sum(fs[1][3]**2,axis=1)))))
if __name__=='__main__':
 ids=[i for i in selected if i in profiles and usable(profiles[i])]
 with ProcessPoolExecutor(max_workers=8) as ex:r=list(ex.map(worker,ids))
 write('batch20/identifiability.csv',r)
 print('frames',len(r),'median',np.median([s['gap_min_px'] for s in r]),'observed',np.median([min(s['observed_fit_rms_A_px'],s['observed_fit_rms_B_px']) for s in r]),flush=True)
