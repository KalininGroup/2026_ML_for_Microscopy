from imaging import *
import json,pandas as pd
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
B=Path('../04B2_crystallographic_symmetry_analysis');D=Path('../02_crystallographic_analysis/data')
def js(x):return json.dumps(x,default=lambda a:a.tolist(),separators=(',',':'))
def row(sid,exp,method,c,fit,start,group='p1',rank=1):
 u,w,y=fit;sim=c.render(fit)
 return dict(sid=sid,exp=exp,method=method,rank=rank,group=group,L=js(c.L),uv=js(u),weights=js(w/max(1e-6,w.max())),gain=w.max(),background=y.mean()-np.sum(w)*c.K.mean(),Mhat=len(u),RMSE=rms(sim-c.im),pearson=np.corrcoef(sim.ravel(),c.im.ravel())[0,1],seconds=time.perf_counter()-start)
