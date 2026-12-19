"""Per-pair trust decisions for atomic-column spacings. Reference-blind. NumPy and SciPy only.
See PROTOCOL.md. The starter finder is imported unchanged from pairs/evidence/Learned."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'pairs'/'evidence'/'Learned'))
import starter_fast
LINK=1.0;CUT=0.25;NAMES=('confidence','margin','disagreement','count_difference')
def detect(image):
    """raw and enhanced starter calls, exactly as archived"""
    r=starter_fast.predict(image,0.,4,CUT);s=starter_fast.predict(image,1.,4,CUT)
    return dict(raw=r['xy'],conf=r['confidence'],enh=s['xy'],enh_conf=s['confidence'],enh_map=s['processed'],image_confidence=r['image_confidence'])
def pairs_of(raw):
    """undirected raw nearest-neighbour pairs, ties kept"""
    if len(raw)<2:return np.empty((0,2),int),np.full(len(raw),np.nan)
    d,ix=cKDTree(raw).query(raw,k=min(len(raw),5));out=set()
    for i in range(len(raw)):
        for dd,j in zip(d[i,1:],ix[i,1:]):
            if dd==d[i,1]:out.add((min(i,int(j)),max(i,int(j))))
    return np.array(sorted(out),int).reshape(-1,2),d[:,1]
def links(raw,enh):
    """index of the enhanced site that is a mutual nearest neighbour within LINK px, else -1"""
    out=np.full(len(raw),-1)
    if len(raw) and len(enh):
        d,j=cKDTree(enh).query(raw);_,i=cKDTree(raw).query(enh)
        ok=(d<=LINK)&(i[j]==np.arange(len(raw)));out[ok]=j[ok]
    return out
def margins(raw,enh_map):
    h,w=enh_map.shape;out=np.empty(len(raw))
    for k,(x,y) in enumerate(raw):
        c,r=int(round(x)),int(round(y));out[k]=enh_map[max(0,r-2):min(h,r+3),max(0,c-2):min(w,c+3)].max()-CUT
    return out
def signals(det):
    """one row per raw pair: indices, link state, and the four pair signals"""
    raw,enh=det['raw'],det['enh'];e,nn=pairs_of(raw);lk=links(raw,enh);m=margins(raw,det['enh_map'])
    med=np.nanmedian(nn) if len(raw)>1 else np.nan;dis=np.abs(nn-med)/med if len(raw)>1 else nn
    cd=(len(raw)-len(enh))/max(1,len(raw));i,j=e[:,0],e[:,1]
    X=np.column_stack([np.minimum(det['conf'][i],det['conf'][j]),np.minimum(m[i],m[j]),np.maximum(dis[i],dis[j]),np.full(len(e),cd)]) if len(e) else np.empty((0,4))
    return dict(e=e,link=lk,X=X,length=np.hypot(*(raw[i]-raw[j]).T) if len(e) else np.empty(0))
def model():return json.loads((HERE/'model.json').read_text())
def score(X,m=None):
    m=m or model();z=(np.asarray(X,float)-m['mean'])/m['scale'];return z@np.array(m['weights'])+m['bias']
def bias_bound(apparent_pm,thickness_nm,oxygen='unknown',readout='fit',pixel_pm=15.625,regime=True):
    """true-shift range in pm for an apparent Ti-O column shift, or None when uncalibrated"""
    f=HERE.parent/'physics-118'/'calibration.json'
    if not(regime and readout=='fit' and abs(pixel_pm-15.625)<1e-6 and f.exists()):return None
    c=json.loads(f.read_text());lo_t,hi_t=(thickness_nm if np.ndim(thickness_nm) else (thickness_nm,thickness_nm))
    use=[k for k,(t,v) in enumerate(zip(c['nm'],c['valid'])) if v and lo_t-1e-9<=t<=hi_t+1e-9]
    if not use:return None
    keys=dict(follows=['joint10'],stays=['Ti5','Ti10','Ti20'],unknown=['Ti5','Ti10','Ti20','joint10','opp10'])[oxygen]
    lo=min(c['gains'][k]['lo'][i] for k in keys for i in use);hi=max(c['gains'][k]['hi'][i] for k in keys for i in use)
    if lo<=0:return dict(gain=(lo,hi),true_pm=None,planes_nm=[c['nm'][i] for i in use])
    a=abs(apparent_pm);return dict(gain=(lo,hi),true_pm=(a/hi,a/lo),planes_nm=[c['nm'][i] for i in use])
def decide(image,pixel_pm=None,threshold=None,**physics):
    """list of per-pair records with a decision each"""
    det=detect(np.asarray(image,float));s=signals(det);m=model();thr=m['threshold'] if threshold is None else threshold;sc=score(s['X'],m) if len(s['e']) else np.empty(0);out=[]
    for k,(i,j) in enumerate(s['e']):
        a,b=s['link'][i],s['link'][j];rec=dict(pair=[int(i),int(j)],raw_px=float(s['length'][k]),score=float(sc[k]),signals=dict(zip(NAMES,map(float,s['X'][k]))))
        if s['length'][k]<=LINK:rec.update(decision='Reject column pair',reason='raw endpoints within 1 px',value_px=None,source=None)
        elif a>=0 and b>=0:
            v=float(np.hypot(*(det['enh'][a]-det['enh'][b])));rec.update(decision='Trust measurement',reason='both endpoints kept by enhancement',value_px=v,source='enhanced')
        elif sc[k]>=thr:rec.update(decision='Re-acquire / adjust denoising',reason='enhancement dropped an endpoint that looks like a real column',value_px=float(s['length'][k]),source='raw fallback')
        else:rec.update(decision='Reject column pair',reason='enhancement dropped an endpoint that looks spurious',value_px=None,source=None)
        if pixel_pm and rec['value_px'] is not None:rec['value_pm']=rec['value_px']*pixel_pm
        out.append(rec)
    return dict(pairs=out,raw=det['raw'].tolist(),enhanced=det['enh'].tolist(),image_confidence=det['image_confidence'],
                counts={d:sum(r['decision']==d for r in out) for d in('Trust measurement','Re-acquire / adjust denoising','Reject column pair')})
if __name__=='__main__':
    im=np.load(sys.argv[1]);im=im[im.files[0]] if hasattr(im,'files') else im
    r=decide(im,pixel_pm=float(sys.argv[2]) if len(sys.argv)>2 else None);print(json.dumps(r['counts'],indent=1))
