"""Post-score mechanism checks only. No values flow to the frozen policy."""
from replay import *
import scipy.ndimage as nd

def split(s):
    e=np.hypot(nd.sobel(s,0),nd.sobel(s,1))/8
    pool=s[e<=np.percentile(e,70)]
    a,b=np.percentile(pool,[20,80])
    for _ in range(10):
        j=pool<.5*(a+b)
        if not j.any() or j.all():break
        a,b=np.median(pool[j]),np.median(pool[~j])
    return a,b
def stress(m,grid,ab,match):
    s=nd.gaussian_filter(grid,.725 if match else 1.45)
    a,b=split(s) if ab is None else ab
    gap=max(5.,b-a)
    cols=[np.clip((s-(a+b)*.5)/gap,-1.4,1.4)]
    # Nearest odd half-size kernels, ties toward smaller size.
    for w in ([15,51] if match else C['windows']):
        mu=nd.uniform_filter(s,w);sd=np.sqrt(np.maximum(0,nd.uniform_filter(s*s,w)-mu*mu))
        cols.append(np.clip((s-mu)/(sd+.25*gap),-2,2))
    bmask=m.predict_proba(np.stack(cols,-1).reshape(-1,3))[:,1]>=.5
    return ev.lift(bmask.reshape(256,256)),float(a),float(b)
def main():
    ds=Dataset('data/processed'); tests=[]
    for h,tr,te in ds.folds():
        model=ev.train([ev.sample(r['roi'],ds.image(r['roi'],B),ds.label(r['roi']),C) for r in tr],C)
        for r in te:
            k=r['roi'];api=Replay(r,ds.image)
            g=ev.bin2(api.request(B).image)
            anchor=split(nd.gaussian_filter(g,1.45))
            b=np.load(R/f'{k}_{B}.npz')
            f=b['base']
            for match in [False,True]:
                for lock in [False,True]:
                    z,a,c=stress(model,ev.bin2(g),anchor if lock else None,match)
                    if not match and not lock: assert np.array_equal(z,b['coarse'])
                    loss=100*(f&~z).mean();gain=100*(~f&z).mean()
                    tests.append(dict(roi=k,original_dark=anchor[0],original_light=anchor[1],
                        coarse_dark=a,coarse_light=c,anchor_lock=lock,matched_support=match,
                        net=abs(gain-loss),directional=max(gain,loss)))
    d=pd.DataFrame(tests)
    d.to_csv(R/'mechanism.csv',index=False)
    print(d.pivot(index='roi',columns=['anchor_lock','matched_support'],values='directional').round(2))
    inner=pd.read_csv(R/'training.csv')
    rows=[]
    for (h,s),g in inner.groupby(['held','validation']):
        for z in ['net','directional']:
            flag=g['low_'+z]<=T;hit=g.low_error<=T
            rows.append(dict(held=h,validation=s,test=z,correct=sum(flag&hit),wrong=sum(flag&~hit),
                missed=sum(~flag&hit),rejected_failure=sum(~flag&~hit)))
    pd.DataFrame(rows).to_csv(R/'inner_checks.csv',index=False)
    print(pd.DataFrame(rows).groupby('test').sum(numeric_only=True))
if __name__=='__main__':main()
