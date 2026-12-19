import sys, io, pickle, json, numpy as np
from scipy.spatial import cKDTree
ALLOWED={('numpy','ndarray'),('numpy.core.multiarray','_reconstruct'),('numpy._core.multiarray','_reconstruct'),('_codecs','encode'),('numpy','dtype')}
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if (m,n) not in ALLOWED: raise RuntimeError((m,n))
        if m=='numpy.core.multiarray': m='numpy._core.multiarray'
        return super().find_class(m,n)
raw=open(sys.argv[1],'rb').read(); hl=int.from_bytes(raw[8:10],'little')
obj=U(io.BytesIO(raw[10+hl:]),encoding='latin1').load()
d=obj.item() if hasattr(obj,'item') else obj
if isinstance(d,np.ndarray): d=d[()]
keys=sorted(d.keys()); PX=0.157
cc=[]; sic=[]; nsi=[]; nC=[]
for k in keys:
    a=np.asarray(d[k],float); xy=a[:,:2]; c=a[:,2].astype(int)
    C=xy[c==0]; S=xy[c==1]; nC.append(len(C)); nsi.append(len(S))
    t=cKDTree(C)
    dd,_=t.query(C,k=4); good=(dd[:,1:]<14).all(1)   # 3 neighbours within ~2.2 Å: interior lattice
    cc+=list(dd[good,1:].ravel())
    if len(S):
        ds,_=t.query(S,k=3); g=(ds<14).all(1)
        sic+=list(ds[g].ravel())
cc=np.array(cc); sic=np.array(sic)
res=dict(frames=len(keys), mean_C_per_frame=float(np.mean(nC)), mean_Si_per_frame=float(np.mean(nsi)),
 CC_px_median=float(np.median(cc)), CC_px_mean=float(cc.mean()), CC_px_std=float(cc.std()), n_CC=len(cc),
 SiC_px_median=float(np.median(sic)) if len(sic) else None, SiC_px_mean=float(sic.mean()) if len(sic) else None,
 SiC_px_std=float(sic.std()) if len(sic) else None, n_SiC=len(sic))
res['scale_A_per_px_from_CC']=1.42/res['CC_px_median']
if len(sic):
  res['SiC_A_median_at_0.157']=res['SiC_px_median']*PX
  res['ratio_SiC_over_CC']=res['SiC_px_median']/res['CC_px_median']
print(json.dumps(res,indent=1))
json.dump(res,open('data_nn.json','w'),indent=1)
np.save('cc_px.npy',cc); np.save('sic_px.npy',sic)
