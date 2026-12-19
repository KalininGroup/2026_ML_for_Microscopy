"""Post-score diagnostics only. No rescoring, model changes, arm selection or filtering."""
from evaluate import *
import pandas as pd
def stencil(idx):
    rows=[]
    for mag in (250000,500000):
        scene=Scene(idx,mag)
        points=[(0,0,0)]+[tuple(a*j for j in v)for v in [(1,0,0),(0,1,0),(0,0,1)]for a in (-1,1)]
        obs=[]
        for t in range(3):
            scene.reset(100+t)
            obs.append([scene.get(p,0)[[17,0]].tolist() for p in points])
        mean=np.mean(obs,axis=0)
        higher=np.sum(mean[1:]>mean[0],axis=0)
        r=dict(field=scene.name,mag=mag,weak_better=int(higher[0]),total_better=int(higher[1]),weak_margin=mean[0,0]-max(mean[1:,0]),ms_margin=mean[0,1]-max(mean[1:,1]),raw=json.dumps(obs))
        rows.append(r)
    return rows
if __name__=='__main__':
    check()
    with ProcessPoolExecutor(4)as pool:values=[r for g in pool.map(stencil,range(4,8))for r in g]
    df=pd.DataFrame(values);df.to_csv(D/'diagnosis.csv',index=False)
    print(df.drop(columns=['raw']).round(4).to_string(index=False))
    u=pd.read_csv(D/'verified.csv');u=u[u.slice=='original'].copy()
    u['focus_only']=(u.end_z!=0)&(u.end_x==0)&(u.end_y==0)
    u['stig_only']=(u.end_z==0)&((u.end_x!=0)|(u.end_y!=0))
    u['both']=(u.end_z!=0)&((u.end_x!=0)|(u.end_y!=0))
    u['left']=u.visited-u.exact
    g=u.groupby(['rule','mag'])[['exact','visited','left','focus_only','stig_only','both','cue_correct','cue_axes','veto','proposals']].sum()
    assert (g[['exact','focus_only','stig_only','both']].sum(axis=1)==64).all()
    g.to_csv(D/'misses.csv');print(g.to_string())

