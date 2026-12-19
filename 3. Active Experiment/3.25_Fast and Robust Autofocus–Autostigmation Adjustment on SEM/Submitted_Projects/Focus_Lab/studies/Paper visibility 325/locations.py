from base import *
PAPER=[(24.37,3.54),(17.92,19.61),(-4.84,25.39),(-20.43,18.55),(-25.26,-3.81),(-18.04,-18.96),(3.23,-25.15),(19.39,-17.28)]
def sites():
    return [(3,i)for i in range(len(PAPER))]+[(i,0)for i in range(8)if i!=3]
def starts(site):
    rng=np.random.default_rng(550100+site)
    patterns=[p for p in itertools.product((1,2),repeat=3) if min(p)!=max(p)]
    return [tuple(int(a*b)for a,b in zip(s,patterns[rng.integers(len(patterns))])) for s in itertools.product((-1,1),repeat=3)]
class Field:
    def __init__(self,idx,site):
        self.idx=idx;self.site=site;self.name=STUBS[idx][0]
        self.t=t=setup_scene(idx)
        assert not t.real_mode and not t.hub and t.real is None
        dx,dy=PAPER[site]
        t.st.stage.update(x=t.st.stage['x']+1e-6*dx,y=t.st.stage['y']+1e-6*dy)
        assert t.st.brightness==50 and t.st.contrast==50
        bc=(getattr(t.st,'cal',None)or {}).get('brightness_contrast')or {}
        self.interval=float(bc.get('contrast_doubling_pct',10.))
        # Evaluator-only. Independent of starting offset. No label, pose or image enters the policy.
        _,ref=frame(t,t.true_wd(),0,0,320045)
        self.wd=ref['true_wd_m'];self.sx=-t.st.hidden['stig_x'];self.sy=-t.st.hidden['stig_y']
        assert ref['stub']==self.name and ref['field_width_m']<6e-6
        self.meta=dict(idx=idx,site=site,field=self.name,dx=dx,dy=dy,wd=self.wd,sx=self.sx,sy=self.sy,width=ref['field_width_m'])
    def request(self,p,i,mode='narrow'):
        t=self.t;t.st.mag=500000 if mode=='narrow' else 250000
        t.st.contrast=50-self.interval*int(mode=='narrow')
        z,x,y=p
        assert 0<self.wd+3e-6*z<.05 and max(abs(self.sx+6*x),abs(self.sy+6*y))<=100
        seed=41100000+100000*self.idx+10000*self.site+100*self.j+i
        a,info=frame(t,self.wd+3e-6*z,self.sx+6*x,self.sy+6*y,seed)
        assert info['stub']==self.name and a.dtype==np.uint8 and a.shape==(388,388)
        return a,info['true_wd_m'],seed
if __name__=='__main__':
    a=PAPER+[(0.,0.)]+old.offsets()
    print('Minimum separation (um)',min(np.linalg.norm(np.subtract(i,j))for i,j in itertools.combinations(a,2)))

