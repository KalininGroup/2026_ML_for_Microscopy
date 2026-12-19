import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, time
from scipy.ndimage import map_coordinates
from latest import *
from latest import _OV
def candidates2(I,rel=0.88):
    e=estimate(I,rel=rel)
    if e is None or not e['ok']: return None
    C=ncc_map(I); v1,v2=e['a'],e['b']; out=[]
    for i in range(-3,4):
        for j in range(0,4):
            if j==0 and i<=0: continue
            v=i*v1+j*v2; L=np.linalg.norm(v)
            if L<0.9 or L>12.5: continue
            lag=v/PX
            col=lag[0]+P//2; row=lag[1]+P//2
            ov=map_coordinates(_OV,[[row],[col]],order=1)[0]/(N*N)
            ncc=map_coordinates(C,[[row],[col]],order=1)[0] if ov>0.03 else np.nan
            out.append(dict(i=i,j=j,L=L,ang=np.degrees(np.arctan2(abs(v[1]),abs(v[0]))),ncc=ncc,ov=ov,vx=v[0],vy=v[1]))
    return dict(l1=e['l1'],l2=e['l2'],th=e['th'],cmax=e['cmax'],v1=v1,v2=v2,cands=out)
if __name__=='__main__':
    ids=list(np.load('imgs_ids.npy')); imgs=np.load('imgs.npy'); res={}
    for k,i in enumerate(ids): res[i]=candidates2(imgs[k])
    pd.to_pickle(res,'cands2.pkl'); print('done',len(res))
