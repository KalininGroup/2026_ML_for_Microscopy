import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, time
from scipy.ndimage import map_coordinates
import latest
from latest import *
from latest import _OV
def candidates(I,rel=0.88):
    e=estimate(I,rel=rel)
    if e is None or not e['ok']: return None
    C=ncc_map(I); v1,v2=e['a'],e['b']; out=[]
    seen=[]
    for i in range(-3,4):
        for j in range(0,4):
            if j==0 and i<=0: continue
            v=i*v1+j*v2; L=np.linalg.norm(v)
            if L<0.9 or L>12.5: continue
            lag=v/PX   # (x,y) px
            if lag[1]<0: lag=-lag
            col=lag[0]+P//2; row=lag[1]+P//2
            ov=map_coordinates(_OV,[[row],[col]],order=1)[0]/(N*N)
            ncc=map_coordinates(C,[[row],[col]],order=1)[0] if ov>0.03 else np.nan
            ang=np.degrees(np.arctan2(abs(v[1]),abs(v[0])))  # 0 = horizontal(x), 90 = vertical
            out.append(dict(i=i,j=j,L=L,ang=ang,ncc=ncc,ov=ov))
    return dict(l1=e['l1'],l2=e['l2'],th=e['th'],cmax=e['cmax'],cands=out)
if __name__=='__main__':
    ids=list(np.load('imgs_ids.npy')); imgs=np.load('imgs.npy'); res={}; t0=time.time()
    for k,i in enumerate(ids):
        res[i]=candidates(imgs[k])
    pd.to_pickle(res,'cands.pkl'); print('done',len(res),'in',round(time.time()-t0),'s; failed:',sum(v is None for v in res.values()))
