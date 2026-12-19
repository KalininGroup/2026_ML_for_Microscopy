from basis import *
from surface import measure
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
def block(i):
    t=setup_scene(i)
    b=(getattr(t.st,'cal',None)or {}).get('brightness_contrast') or {}
    gain=2.**((t.st.contrast-50.)/float(b.get('contrast_doubling_pct',10.)))
    offset=(t.st.brightness-50.)*float(b.get('brightness_per_pct',.02))
    rows=[]
    for j,p in enumerate([(0,0,0),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]):
        for rep in range(16):
            seed=3100000+100*i+rep
            a,info=scan(t,i,250000,p,seed)
            ne=info['electrons_per_pixel']
            rng=np.random.default_rng(seed)
            g=.3/imaging.reference_level('AsB' if t.st.detector=='aBSD' else t.st.detector,t.st.volts*1e-3)
            sig=(rng.poisson(info['_clean']).astype(np.float32) if ne<5e4 else info['_clean'])/ne
            x=sig*g+rng.normal(0,.01,sig.shape).astype('float32')
            y=(.5+(x-.4)*gain*1.2+offset)*255
            half=(.5+(x-.4)*(gain*.5)*1.2+offset)*255
            assert np.array_equal(a,(np.clip(y,0,255)+.5).astype('uint8'))
            imgs={'affine':y,'round_only':np.floor(y+.5),'clip_only':np.clip(y,0,255),'delivered':a,'half':np.floor(np.clip(half,0,255)+.5)}
            rows.append(dict(field=STUBS[i][0],idx=j,rep=rep,lower=(y<0).mean(),upper=(y>255).mean(),half_upper=(half>255).mean(),**{k:measure(m)[0]for k,m in imgs.items()}))
    return rows
if __name__=='__main__':
    lockcheck()
    with ProcessPoolExecutor(2) as pool:r=[v for g in pool.map(block,range(8))for v in g]
    a=pd.DataFrame(r)
    old=pd.read_csv(D/'surfaces.csv')
    b=old[(old.view=='wide')&(old.source=='frame')]
    q=a.merge(b,on=['field','idx','rep'],validate='one_to_one')
    assert len(q)==896 and max(abs(q.delivered-q.weak))<1e-8
    save('conversion.csv',r)
    v=a.groupby(['field','idx']).mean()
    z=v.xs(0,level=1);s=z-v.drop(index=0,level=1).groupby(level=0).max()
    result=z[['lower','upper','half_upper']].join(s[['affine','round_only','clip_only','delivered','half']])
    result.to_csv(D/'conversion_summary.csv')
    print(result.round(5).to_string())
    print((result.iloc[:,3:]>0).sum())

