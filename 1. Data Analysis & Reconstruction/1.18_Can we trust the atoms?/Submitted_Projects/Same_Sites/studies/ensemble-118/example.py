"""Save a crop of one test frame of the second series (Vasudevan and Duscher, CC BY 4.0) as raw, starter-smoothed and ensemble-mean images with labelled
detections, for the figure. No image of the first series is stored in this repository.
Usage: python -E -B example.py   (needs VASUDEVAN118 and the GPU). Run after the held-out run."""
import numpy as np
from scipy import ndimage as ndi
import ens118 as E
ms=E.load(E.HERE/'weights-synthetic.pt');get=E.R.stack();C=E.R.consensus(get,0,0);k=C['test'][0];img=C['imgs'][k];maps=np.stack([E.norm(D) for D in E.apply(ms,img)])
A=E.arms(img,maps,*E.DET);y0,x0,n=190,190,132;out=dict(raw=E.scale(img)[y0:y0+n,x0:x0+n],starter=ndi.gaussian_filter(E.scale(img),1.)[y0:y0+n,x0:x0+n],ensemble=maps.mean(0)[y0:y0+n,x0:x0+n],spread=maps.std(0)[y0:y0+n,x0:x0+n],frame=k)
for a in('raw','starter','ensemble'):
    xy=np.asarray(A[a],float).reshape(-1,2);lab,_=E.R.label_sites(xy,C['shifts'][k],C);q=(xy[:,0]>=x0)&(xy[:,0]<x0+n-1)&(xy[:,1]>=y0)&(xy[:,1]<y0+n-1)
    out[a+'_xy']=xy[q]-[x0,y0];out[a+'_lab']=lab[q]
np.savez_compressed(E.HERE/'example.npz',**out);print({a:(int((out[a+'_lab']==1).sum()),int((out[a+'_lab']==0).sum())) for a in('raw','starter','ensemble')})
