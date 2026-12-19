"""Detections for every arm and cohort, from images only. Opens no reference. Usage: python -E -B detect.py"""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,median_filter
from scipy.signal import wiener
here=Path(__file__).resolve().parent;root=here.parent;inp=root/'identity'/'inputs';out=here/'detections';out.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'pairs'/'evidence'/'Learned'));import starter_fast as S
ARMS={'raw':lambda x:(x,0.),'gauss_archived':lambda x:(x,1.),'gauss_first':lambda x:(gaussian_filter(x,1.),0.),'median':lambda x:(median_filter(x,size=3),0.),'wiener':lambda x:(wiener(x,5),0.)}
def rd(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k] for k in v.files}
def run(x,arm):
    try:
        with np.errstate(all='ignore'):y,s=ARMS[arm](x)
        if not np.isfinite(y).all():return np.empty((0,3)),'non-finite filter output'
        o=S.predict(y,s,4,.25);return np.column_stack([o['xy'],o['confidence']]).reshape(-1,3),''
    except Exception as e:return np.empty((0,3)),type(e).__name__+': '+str(e)[:80]
if __name__=='__main__':
    for ds in('dev','synthetic','experimental','wei'):
        im=rd(inp/ds/'images.npz');sv=rd(inp/ds/'starter.npz');res={a:[] for a in ARMS};fail=[]
        for i,shape in enumerate(im['shape']):
            x=im['values'][im['cut'][i]:im['cut'][i+1]].reshape(shape).astype(float)
            for a in ARMS:
                d,err=run(x,a);res[a].append(d)
                if err:fail.append((i,a,err))
            assert np.array_equal(res['raw'][-1],sv['raw'][sv['r'][i]:sv['r'][i+1]]) and np.array_equal(res['gauss_archived'][-1],sv['sm'][sv['b'][i]:sv['b'][i+1]]),(ds,i)
        save={}
        for a in ARMS:save[a]=np.concatenate(res[a]);save[a+'_cut']=np.concatenate([[0],np.cumsum([len(d) for d in res[a]])])
        np.savez_compressed(out/(ds+'.npz'),**save);(out/(ds+'-failures.json')).write_text(json.dumps(fail,indent=1))
        print(ds,'images',len(im['shape']),{a:len(save[a]) for a in ARMS},'failures',len(fail),flush=True)
    (here/'detections.sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*'))},indent=1))
