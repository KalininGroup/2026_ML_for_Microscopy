"""Numerical forecast conditional on published filling. No reported angle fields are read."""
import argparse,sys,json,hashlib
from pathlib import Path
from inputs import np,load,SELECTED
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'holdout'))
from response import PARAMS,official,render,write,hashfile,theory_index
import paired_response as warm
TAGS=('6K','11.6K','0.33K')
BLOCK=np.arange(35)//5
PHASE=np.arange(35)%10
W=np.random.Generator(np.random.PCG64(2026121721)).integers(7,size=(2000,7))
WEIGHTS=np.eye(7)[W].sum(1)[:,BLOCK]
def sample(src,k,both):
    x,B,mask=load(src,k)
    i=np.argmin(abs(B-.05)) if both else np.argmin(abs(B))
    assert np.isclose(B[i],.05 if k!='fig1d' or both else 0.)
    with np.load(src/'experiment'/'yu2022'/(k+'.npz'),allow_pickle=False) as t:
        y=t['dmu_dn'][i,:].astype(float)
    good=mask[i]&np.isfinite(y)
    x=x[good];y=y[good]
    lo=np.searchsorted(x,-3.5,side='right')-1
    hi=np.searchsorted(x,3.5,side='left')
    assert lo>=0 and hi<len(x) and np.diff(x[lo:hi+1]).max()<=.04
    fine=np.interp(np.arange(-3500,3501)/1000.,x,y)
    avg=(.5*(fine[:-1]+fine[1:])).reshape(70,100).mean(1)
    pos,neg=avg[35:],avg[:35][::-1]
    return dict(paired=(pos+neg)/2,electron=pos,hole=neg)

def curve(d,common=None):
    info,t=render(d,common)
    if t is None:return None
    return np.diff(np.column_stack((np.zeros(len(t)),t)),axis=1)*10.

def libraries(thermal,cold):
    full=official()
    group={'public':{},'6K':{},'11.6K':{}}
    if cold is not None:group['0.33K']={}
    for r in sorted(theory_index(),key=lambda z:tuple(z[k] for k in PARAMS)):
        v=tuple(float(r[k]) for k in PARAMS)
        slug='th%03d_e%02d_r%d_T'%(round(v[0]*100),int(v[1]),round(v[2]*10))
        group['public'][v]=full[r['name']]
        for lab,T in (('6K',6.),('11.6K',11.6),('0.33K',.33)):
            if lab not in group:continue
            base=cold if lab=='0.33K' else thermal
            path=base/(slug+'%03d'%round(T*10))
            if lab=='0.33K' and (path/'no_convergence.json').exists():
                assert json.loads((path/'no_convergence.json').read_text())['retained']==0
                group[lab][v]=dict(name=r['name'],**dict(zip(PARAMS,v)),at=np.empty(0),arr=np.empty((4,0)),rejected=41)
            else:
                group[lab][v]=warm.load(path,r,T)
    out={}
    def pack(k,z):
        pairs=[(u,d) for u,d in z.items() if d is not None]
        out[k]=(np.array([u for u,d in pairs]).reshape(-1,3),np.array([d for u,d in pairs]).reshape(-1,4,35))
    for k,z in group.items():pack(k,{u:curve(d) for u,d in z.items()})
    if cold is not None:
        common={u:sorted(set.intersection(*(set(group[k][u]['at']) for k in TAGS))) for u in group['6K']}
        for k in TAGS:pack(k+'_common',{u:curve(d,common[u]) for u,d in group[k].items()})
        assert all(np.array_equal(out['6K_common'][0],out[k+'_common'][0]) for k in TAGS)
    return out,group

def design(X,y,tr):
    h=X[:,tr]
    z=y[tr]
    m=h.mean(axis=1,keepdims=True)
    y0=z.mean()
    d=h-m
    ss=(d*d).sum(axis=1)
    scale=np.maximum(0,(d@(z-y0))/np.maximum(ss,1e-27))
    return y0+scale[:,None]*(X-m)

def boot(X,y):
    # Seven blocks resampled with their multiplicities. Nonnegative slope.
    ww=WEIGHTS/35.
    x=ww@X.T
    den=np.maximum(ww@(X*X).T-x*x,1e-27)
    cov=(ww*y)@X.T-(ww@y)[:,None]*x
    score=np.maximum(0,cov)**2/den
    win=np.argmax(score,axis=1)
    # Check literal repeated-row least squares on fixed resamples.
    for j in (0,19,400,1026,1999):
        idx=np.concatenate([np.flatnonzero(BLOCK==i) for i in W[j]])
        point=design(X,y,idx)
        loss=((point[:,idx]-y[idx])**2).mean(1)
        assert abs(loss[win[j]]-loss.min())<2.e-8*np.var(y)
    return win

def predictions(X,y,tr,te):
    ybar=y[tr].mean()
    allfit=design(X,y,tr)
    j=int(np.sum((allfit[:,tr]-y[tr])**2,axis=1).argmin())
    tx=np.arange(len(y))
    z=np.array([y[tr&(PHASE==k)].mean() if np.any(tr&(PHASE==k)) else ybar for k in range(10)])
    return j,np.stack((allfit[j,te],np.full(te.sum(),ybar),
                          np.interp(tx[te],tx[tr],y[tr]),z[PHASE[te]]))

def estimate(v,X,y):
    assert np.isfinite(y).all() and np.var(y)>0
    tr=np.ones(35,dtype=bool)
    scale=(y-y.mean())@(y-y.mean())
    F=design(X,y,tr)
    loss=np.sum((F-y)**2,axis=1)/scale
    i=int(loss.argmin())
    wins=boot(X,y)
    angles,counts=np.unique(v[wins,0],return_counts=True)
    masks=np.arange(35)
    folds=[];pred=np.full((4,35),np.nan)
    for k in range(7):
        te=BLOCK==k
        tr=(masks<5*k-1)|(masks>=5*(k+1)+1)
        j,p=predictions(X,y,tr,te)
        probe=y.copy();probe[~tr]=10000.+np.flatnonzero(~tr)
        j2,p2=predictions(X,probe,tr,te)
        assert j2==j and np.array_equal(p,p2)
        pred[:,te]=p
        folds.append(dict(point=v[j].tolist(),test_count=int(te.sum()),train_count=int(tr.sum())))
    cv=np.sum((pred-y)**2,axis=1)/scale
    assert np.isfinite(cv).all()
    return dict(n=len(v),sparse=len(v)<20,point=v[i].tolist(),loss=float(loss[i]),
        profile={f'{a:.2f}':float(loss[v[:,0]==a].min()) for a in np.unique(v[:,0])},
        sd_angular=float(np.std(v[wins,0],ddof=1)),
        angle_frequency={f'{a:.2f}':int(n) for a,n in zip(angles,counts)},
        folds=folds,cv=dict(zip(['physics','mean','interpolate','periodic'],map(float,cv))),
        gain=float(cv[1]-cv[0]),passed=bool(cv[1]-cv[0]>=.02))

def controls(V,X):
    tests=[]
    for i,x in enumerate(X):
        y=x*.7-4.3
        f=design(X,y,np.ones(35,dtype=bool))
        mse=np.sum((f-y)**2,axis=1)/np.sum((y-y.mean())**2)
        assert mse[i]<1.e-18
        tests.append(int(mse.argmin())==i)
    return dict(n=len(tests),exact=int(sum(tests)),residual_check=True)

def main(a):
    tables,raw=libraries(a.thermal,a.cold)
    check={}
    for k,(v,t) in tables.items():
        check[k]=controls(v,t[:,0])
        print(k,check[k],flush=True)
    tests={}
    for target in SELECTED:
        cases=sample(a.source,target,False)
        cases['both_fields']=sample(a.source,target,True)['paired']
        report=tests[target]={}
        for key,(v,t) in tables.items():
            report[key]=estimate(v,t[:,0],cases['paired']) if len(v) else {'n':0,'sparse':True}
        v,t=tables['6K']
        for k,y in cases.items():
            if k!='paired':report['6K_'+k]=estimate(v,t[:,0],y)
        for k,i in [('unsubtracted',1),('V_only',2)]:
            report['6K_'+k]=estimate(v,t[:,i],cases['paired'])
        x=report['6K']
        print('primary',target,x['point'],x['loss'],x['cv'],flush=True)
        fixed=tuple(x['point']);as_is={}
        for k,d in raw.items():
            f=curve(d[fixed])
            if f is None:as_is[k]=None;continue
            y=cases['paired']
            z=design(f[:1],y,np.ones(35,dtype=bool))[0]
            as_is[k]=float(np.sum((z-y)**2)/np.sum((y-y.mean())**2))
        report['6K_winner_loss']=as_is
    ans=dict(tests=tests,controls=check,source=SELECTED,principal=all(t['6K']['passed'] for t in tests.values()),
             plan=hashfile(HERE/'THERMODYNAMIC.md'),code=hashfile(Path(__file__)))
    write(a.out,ans)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--thermal',required=True,type=Path)
    p.add_argument('--cold',type=Path)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    main(p.parse_args())
