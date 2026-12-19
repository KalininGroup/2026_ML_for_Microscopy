"""Threshold control from PROTOCOL.md: filtering first is the starter's pipeline at another cutoff. Usage: python -E -B control.py"""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
here=Path(__file__).resolve().parent;root=here.parent
L=json.loads((here/'protocol.lock.json').read_text())
for n,h in L['sha256'].items():assert hashlib.sha256((here/n).read_bytes()).hexdigest()==h,n
sys.path.insert(0,str(root/'pairs'/'evidence'/'Learned'));sys.path.insert(0,str(root/'benchmark'/'study'));import starter_fast as S,matching
inp=root/'identity'/'inputs';det=root/'denoisers-118'/'detections'
def rd(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k] for k in v.files}
def edges(xy):
    if len(xy)<2:return []
    d,ix=cKDTree(xy).query(xy,k=min(len(xy),5));out=set()
    for i in range(len(xy)):
        for dd,j in zip(d[i,1:],ix[i,1:]):
            if dd==d[i,1]:out.add((min(i,int(j)),max(i,int(j))))
    return sorted(out)
GRID=(0.10,0.15,0.20,0.25,0.30);out={}
for ds in('synthetic','experimental','wei'):
    im=rd(inp/ds/'images.npz');ref=rd(inp/ds/'reference.npz');D=rd(det/(ds+'.npz'));teq=[];same=0;skipped=0
    acc={('starter',t):np.zeros(5) for t in GRID};acc[('filtered first',0.25)]=np.zeros(5)   # tp, pred, ref, measurable, edges
    def add(key,p,xy,E):
        ix,_=matching.match(p,xy,2.);got=np.zeros(len(xy),bool);got[ix[:,1]]=True
        acc[key]+=[len(ix),len(p),len(xy),sum(got[a] and got[b] for a,b in E),len(E)]
    for i,shape in enumerate(im['shape']):
        x=im['values'][im['cut'][i]:im['cut'][i+1]].reshape(shape).astype(float);lo,hi=np.percentile(x,[1,99]);g=gaussian_filter(x,1.);lo2,hi2=np.percentile(g,[1,99])
        t=(lo2+.25*(hi2-lo2)-lo)/max(hi-lo,1e-12);teq.append(t);first=D['gauss_first'][D['gauss_first_cut'][i]:D['gauss_first_cut'][i+1],:2]
        if 0<=t<=1:
            p=S.predict(x,1.,4,float(t))['xy'];same+=int(p.shape==first.shape and (len(p)==0 or float(np.abs(p-first).max())<1e-9))   # protocol said exactly; sub-pixel refinement differs in the last bits
        else:skipped+=1
        if ds!='wei':
            xy=ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float);E=edges(xy);add(('filtered first',0.25),first,xy,E)
            for tt in GRID:add(('starter',tt),S.predict(x,1.,4,tt)['xy'],xy,E)
    teq=np.array(teq);row=dict(images=int(len(teq)),identical_at_equivalent_cutoff=same,outside_0_1=skipped,t_eq=dict(median=float(np.median(teq)),p5=float(np.percentile(teq,5)),p95=float(np.percentile(teq,95)),min=float(teq.min()),max=float(teq.max())))
    print('\n%s: %d images, identical detections at the equivalent cutoff in %d (%d outside 0..1); t_eq median %.3f, 5th-95th %.3f-%.3f, range %.3f-%.3f'%(ds,len(teq),same,skipped,*[row['t_eq'][k] for k in('median','p5','p95','min','max')]))
    if ds!='wei':
        row['sweep']=[]
        for (name,tt),v in acc.items():
            r=dict(arm=name,cutoff=tt,precision=v[0]/max(1,v[1]),recall=v[0]/max(1,v[2]),measurable=v[3]/max(1,v[4]),extra=int(v[1]-v[0]),missing=int(v[2]-v[0]));row['sweep'].append(r)
            print('  %-14s cutoff %.2f  precision %.4f  recall %.4f  measurable %.4f  extra %6d  missing %6d'%(name,tt,r['precision'],r['recall'],r['measurable'],r['extra'],r['missing']))
    out[ds]=row
(here/'control.json').write_text(json.dumps(out,indent=1)+'\n')
