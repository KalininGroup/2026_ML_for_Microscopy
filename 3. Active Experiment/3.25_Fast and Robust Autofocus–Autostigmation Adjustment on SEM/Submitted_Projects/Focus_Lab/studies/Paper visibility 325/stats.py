from base import *
import pandas as pd
def geometry():
    g=pd.read_csv(D/'poses.csv')
    assert len(g)==10*35*2*18*10
    q=g[g.z.abs()<=1].groupby(['site','window','flat','source','z','x','y']).low.mean().reset_index()
    angles=pd.read_csv(D/'depth.csv').set_index(['site','window']).theta2
    out=[]
    for (site,window,flat,source),b in q.groupby(['site','window','flat','source']):
        assert len(b)==27
        z,x,y=b[['z','x','y']].to_numpy().T
        X=np.array([np.ones(27),z,x,y,z*z,x*x,y*y,z*x,z*y,x*y]).T
        w=np.log(np.maximum(1e-12,b.low.values))
        h,_,rank,_=np.linalg.lstsq(X,w,rcond=None)
        assert rank==10
        M=np.diag(h[4:7])*2;M[0,1]=M[1,0]=h[7];M[0,2]=M[2,0]=h[8];M[1,2]=M[2,1]=h[9]
        ev,vec=np.linalg.eigh(-M)
        ang=angles[site,window]
        cosine=abs(vec[:,0]@np.array([-1,np.cos(ang),np.sin(ang)]))/np.sqrt(2)
        denom=np.sum((w-w.mean())**2)
        r2=1-((X@h-w)**2).sum()/denom if denom>0 else 0
        best=b.loc[b.low.idxmax()]
        out.append(dict(site=site,window=window,flat=flat,source=source,cosine=cosine,rank=np.linalg.matrix_rank(M),centre_top=int(best.z==best.x==best.y==0),z=int(best.z),x=int(best.x),y=int(best.y),
            r2=r2,condition=np.linalg.cond(M),small=ev.min(),large=ev.max(),design_condition=np.linalg.cond(X)))
    df=pd.DataFrame(out)
    df.to_csv(D/'curvature.csv',index=False)
    print(df.query("source=='frame' and flat==0 and window=='full'").round(3).to_string(index=False))
def control():
    df=pd.read_csv(D/'verified.csv')
    records=[]
    for name,g in [('paper',df[df.field=='paper']),('other',df[df.field!='paper'])]:
        print(name)
        p=g.groupby('arm')[['exact','visited','total','travel','err','zerr','stigerr']].mean()
        print(p.round(4))
        tab=g.pivot(index=['field','site','start'],columns='arm',values='exact')
        grp=tab.groupby(level=[0,1]).sum()
        print(grp)
        grp.to_csv(D/(name+'_sites.csv'))
        for method in ['auto','conditional']:
            for alt in ('full','centre','random','weakest'):
                d=tab[method]-tab[alt];groups=d.groupby(level=[0,1]).mean()
                records.append(dict(subset=name,arm=method,base=alt,gap=d.mean(),wins=int((d>0).sum()),losses=int((d<0).sum()),positive=int((groups>0).sum()),negative=int((groups<0).sum()),omit_min=min((groups.sum()-v)/(len(groups)-1)for v in groups)))
    r=pd.DataFrame(records);r.to_csv(D/'effects.csv',index=False)
    print(r.round(3).to_string(index=False))
    h=df[df.arm=='full'].copy();h['miss']=1-h.exact
    print(h.groupby([h.field=='paper','low'])['miss'].agg(['sum','size','mean']))
if __name__=='__main__':
    lockcheck()
    if (D/'poses.csv').exists():geometry()
    if (D/'verified.csv').exists():control()

