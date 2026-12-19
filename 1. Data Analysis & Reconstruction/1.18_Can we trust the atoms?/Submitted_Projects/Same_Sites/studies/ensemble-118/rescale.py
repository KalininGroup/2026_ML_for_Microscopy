"""Run afterwards, no rule: does resampling an image so that its column spacing falls in the training range remove the loss on the Wei images?
The spacing is estimated without labels, as the median nearest-neighbour distance of the starter's own detections. The image is resampled
(bilinear) by TARGET/spacing, the ensemble detector is run, and the coordinates are scaled back. TARGET is the median spacing of the training images.
Usage: python -E -B rescale.py   (needs the GPU and wei.json; writes rescale.json)"""
import json,sys,importlib.util
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import ens118 as E
M=E.ROOT/'method-118';sys.path.insert(0,str(M))
import common as C
_s=importlib.util.spec_from_file_location('method118_score',M/'score.py');SC=importlib.util.module_from_spec(_s);_s.loader.exec_module(SC)
W=json.loads((E.HERE/'wei.json').read_text());TARGET=W['spacing_px']['synthetic']['median'];LO,HI=W['training_range_px']
def est(p):return float(np.median(cKDTree(p).query(p,k=2)[0][:,1])) if len(p)>2 else float('nan')
def detect(x,ms):
    maps=np.stack([E.norm(d) for d in E.apply(ms,x)]);return E.arms(x,maps,*E.DET)
def rescaled(x,ms,s):
    """ensemble detections of x after resampling by TARGET/s, in the pixel coordinates of x"""
    f=TARGET/s;y=ndi.zoom(x,f,order=1);fy,fx=y.shape[0]/x.shape[0],y.shape[1]/x.shape[1]
    p=np.asarray(detect(y,ms)['ensemble'],float).reshape(-1,2);return p/np.array([fx,fy]) if len(p) else p
def run(which,ms):
    inp=E.ROOT/'identity'/'inputs'/which;im=C.rd(inp/'images.npz');ref=C.rd(inp/'reference.npz');n=len(im['shape']);D={a:[] for a in('starter','rule','ensemble','rescaled')};used=0;sp=[]
    for i in range(n):
        x=im['values'][im['cut'][i]:im['cut'][i+1]].reshape(im['shape'][i]).astype(float);A=detect(x,ms);st=np.asarray(A['starter'],float).reshape(-1,2);en=np.asarray(A['ensemble'],float).reshape(-1,2)
        s=est(st);sp.append(s);D['starter'].append(st);D['ensemble'].append(en);D['rule'].append(C.find(x,1.,C.rule_cut(C.t_eq(x)))[0][:,:2])
        if np.isfinite(s) and not LO<=s<=HI:D['rescaled'].append(rescaled(x,ms,s));used+=1
        else:D['rescaled'].append(en)
    refs=[ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float) for i in range(n)];C.ARMS=tuple(D)
    S,NE,PE=SC.per_image(refs,lambda a,i:D[a][i]);t=SC.table(S,NE,PE)
    return dict(images=n,resampled=used,reference_spacings=t['_reference_spacings'],table={a:{k:t[a][k] for k in('measurable','measurable_percent','extra','missing','f1','own_error_px')} for a in D})
ms=E.load(E.HERE/'weights-synthetic.pt');out=dict(target_px=TARGET,training_range_px=[LO,HI],note='run after the registered test; no rule')
for which in('wei','experimental'):
    out[which]=run(which,ms);print(which,out[which]['images'],out[which]['resampled'],{a:(v['measurable'],round(v['measurable_percent'],1),v['extra'],round(v['f1'],3),round(v['own_error_px'],3)) for a,v in out[which]['table'].items()},flush=True)
(E.HERE/'rescale.json').write_text(json.dumps(out,indent=1))
