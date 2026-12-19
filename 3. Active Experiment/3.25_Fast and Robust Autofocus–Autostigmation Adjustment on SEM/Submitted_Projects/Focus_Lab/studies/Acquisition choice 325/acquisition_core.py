from pathlib import Path
import numpy as np,sys,json,os,csv,itertools,gzip,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
D=Path(__file__).parent
T=D.parent/'Target departures 325'
sys.path.insert(0,str(T))
from basis import setup_scene,STUBS,P,E,C,V,one,loadmodel,frame,run,policy,decode,sha,cv2,save as old_save
def writecsv(p,rows):
    with (D/p).open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def lockcheck():
    data=json.loads((D/'frozen.json').read_text())
    for name,value in data['digests'].items():
        assert sha(name)==value,name
def offsets():
    return [(13.33,-7.21),(-16.29,11.38)]
def positions(site):
    rng=np.random.default_rng(9521+site)
    patterns=[p for p in itertools.product((1,2),repeat=3) if min(p)!=max(p)]
    return [tuple(int(a*b)for a,b in zip(s,patterns[rng.integers(len(patterns))])) for s in itertools.product((-1,1),repeat=3)]
class Field:
    def __init__(self,idx,site):
        self.idx=idx;self.site=site;self.name=STUBS[idx][0]
        self.t=t=setup_scene(idx)
        assert not t.real_mode and not t.hub and t.real is None
        dx,dy=offsets()[site]
        t.st.stage.update(x=t.st.stage['x']+1e-6*dx,y=t.st.stage['y']+1e-6*dy)
        assert t.st.brightness==50 and t.st.contrast==50
        bc=(getattr(t.st,'cal',None)or {}).get('brightness_contrast')or {}
        self.interval=float(bc.get('contrast_doubling_pct',10.))
        # Evaluator labels only. No pixels or state from this call are given to the choice rule.
        _,ref=frame(t,t.true_wd(),0,0,320045)
        self.wd=ref['true_wd_m'];self.sx=-t.st.hidden['stig_x'];self.sy=-t.st.hidden['stig_y']
        assert ref['stub']==self.name and ref['field_width_m']<6e-6
        self.meta=dict(idx=idx,site=site,field=self.name,dx=dx,dy=dy,wd=self.wd,sx=self.sx,sy=self.sy,width=ref['field_width_m'])
    def acquire(self,mode,p,i):
        key=(mode,p,i)
        if key not in self.cache:
            hi=mode in ['zoom','both']
            t=self.t;t.st.mag=500000 if hi else 250000
            t.st.contrast=50-self.interval*int(mode in ['gain','both'])
            z,x,y=p
            assert 0<self.wd+3e-6*z<.05 and max(abs(self.sx+6*x),abs(self.sy+6*y))<=100
            seed=28100000+100000*self.idx+10000*self.site+100*self.j+i
            a,info=frame(t,self.wd+3e-6*z,self.sx+6*x,self.sy+6*y,seed)
            assert info['stub']==self.name and a.dtype==np.uint8 and a.shape==(388,388)
            if i==0 and mode=='wide':self.preview=a.copy()
            ft=one(a)
            assert np.isfinite(ft).all()
            self.cache[key]=ft
            self.writer.writerow([self.j,i,mode,*p,seed,info['true_wd_m'],hashlib.sha256(a.tobytes()).hexdigest(),*ft])
        return self.cache[key]
def route(arm):
    mode=arm.split('_')[0]
    if mode=='high':mode='zoom'
    return mode,arm.endswith('_plain'),'plain'if arm.endswith('_plain')else 'agreement'
def navigate(arm,s,acquire,net,mat):
    mode,_,kind=route(arm)
    short=arm.startswith(('zoom_','gain_','both_'))
    if short:acquire('wide',s,0)
    def get(p,i):return acquire(mode,p,i+int(short))
    r=run(s,get,net,mat,kind,policy,cap=23 if short else 25)
    if short:acquire('wide',tuple(r['end']),r['requests']+1)
    r['total']=r['requests']+2*int(short)
    assert r['total']<=25
    return r

