"""One-device chemical-potential holdout. This program never reads metadata for this device."""
from pathlib import Path
import argparse, csv, hashlib, json
import numpy as np
from cascade_hunters import theory_index, load_theory
from cascade_hunters.io import data_dir

X=np.arange(36)/10.
P=X[1:]
PARAMS=('theta','eps','w0w1')
METHODS=('corrected','unsubtracted','V_total','W_total')


def hashfile(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if path.exists():
        assert path.read_text()==data,f'Refusing to overwrite changed forecast at {path}'
    else:
        path.write_text(data)


def observed():
    src=data_dir()/'experiment/zhang2026/fig2c_mu.npz'
    with np.load(src,allow_pickle=False) as z:
        x,t,y=[z[k] for k in ('nu','T_K','mu_meV')]
    assert np.isfinite(y).all() and (np.diff(x)>0).all() and x[0]<=0 and x[-1]>=X[-1]
    out={}
    for temp,values in zip(t,y):
        a=np.interp(X,x,values)
        out[round(float(temp),4)]=a[1:]-a[0]
    assert len(out)==16 and min(out,key=lambda a:abs(a-11.6))==11.46
    return out,hashfile(src)


def source(name,params,thf,nu,mu,n_f,converged=None):
    nu,mu,n_f=map(np.asarray,(nu,mu,n_f))
    if converged is None:
        converged=np.ones(len(nu),bool)
    assert np.isfinite(nu[converged]).all()
    at=np.rint(nu*10.)/10.
    ok=converged & (np.abs(nu-at)<.0002)
    assert np.isfinite(mu[ok]).all() and np.isfinite(n_f[ok]).all()
    f=8.*(n_f-.5)
    c=nu-f
    W,V=float(thf['WAV']),float(thf['V'])
    assert abs(W-(thf['W1']+thf['W3'])/2)<1e-8
    raw=np.array([mu-W*f-V*c,mu,mu-V*nu,mu-W*nu])
    return dict(name=name,**dict(zip(PARAMS,map(float,params))),at=at[ok],arr=raw[:,ok],
                rejected=int(sum(converged & ~ok)))


def official():
    records={}
    for row in sorted(theory_index(),key=lambda z:z['name']):
        name=row['name']
        m=load_theory(name,mirror=False).meta
        assert np.isclose(m['T'],11.6)
        records[name]=source(name,[row[k] for k in PARAMS],m['params']['thf'],m['nu_exact'],m['mu'],m['n_f'])
    assert len(records)==86
    return records


def render(s,common=None):
    at=s['at']
    mask=np.ones(len(at),bool) if common is None else np.isin(at,common)
    u=at[mask]
    assert not len(u) or (np.diff(u)>0).all()
    gap=float(np.round(np.max(np.diff(u)[u[:-1]<3.5]),6)) if len(u)>1 and u[0]<3.5 else None
    d={k:v for k,v in s.items() if k not in ('at','arr')}
    d.update(n=len(u),gap=gap,first=float(u[0]) if len(u) else None,last=float(u[-1]) if len(u) else None)
    base=bool(len(u) and u[0]==0 and u[-1]>=3.5)
    d.update(eligible=base and gap<=.3 and len(u)>=34,strict=base and gap<=.2 and len(u)>=38)
    if not d['eligible']:
        return d,None
    Ys=np.array([np.interp(X,u,a[mask]) for a in s['arr']])
    return d,Ys[:,1:]-Ys[:,0,None]


def stack(records):
    a,b=[],[]
    for name in sorted(records):
        d,t=render(records[name])
        a.append(d)
        if t is not None:b.append(t)
    return a,np.stack(b,axis=1)


def rmse(e):
    return np.sqrt(np.mean(e**2,axis=-1))


def rank(info,curves,y,gain=False,leading=5):
    assert [z['name'] for z in info]==sorted(z['name'] for z in info)
    assert curves.shape==(len(info),len(y))
    if gain:
        dx=curves-curves.mean(axis=1,keepdims=True)
        a=np.maximum(0,(dx@y)/(dx**2).sum(axis=1))
        b=y.mean()-a*curves.mean(axis=1)
        curves=a[:,None]*curves+b[:,None]
    cost=rmse(curves-y)
    order=np.argsort(cost,kind='stable')
    angles=np.array([k['theta'] for k in info])
    def row(i):
        d={k:info[i][k] for k in ('name',)+PARAMS}
        d.update(rmse=float(cost[i]))
        if gain:d.update(gain=float(a[i]),offset_meV=float(b[i]))
        return d
    runner=next((i for i in order if angles[i]!=angles[order[0]]),None)
    return dict(best=row(order[0]),top=[row(i) for i in order[:leading]],
                margin=float(cost[runner]-cost[order[0]]) if runner is not None else None,
                angular_profile={f'{a:.2f}':float(cost[angles==a].min()) for a in np.unique(angles)})


def folds():
    u=np.arange(len(P))
    for k in range(7):
        test=(u>=k*5)&(u<k*5+5)
        train=(u<k*5-1)|(u>k*5+5)
        assert np.sum(test)==5 and not (test&train).any()
        yield train,test


def blocked(info,curves,y):
    designs={'slope':P[:,None],'cubic':np.stack((P,P**2,P**3),axis=1),
             'hinges':np.maximum(P[:,None]-np.arange(4)[None,:],0),'constant':np.ones_like(P[:,None])}
    near=np.array([i for i,k in enumerate(info) if round(k['theta'],2) in (1.04,1.06)])
    ids=dict(grid=np.arange(len(info)),near=near)
    out={k:np.full_like(y,np.nan) for k in [*designs,*ids]}
    splits=[]
    for train,test in folds():
        fold=dict(left=float(P[test].min()),right=float(P[test].max()))
        for k,M in designs.items():
            coef=np.linalg.lstsq(M[train],y[train],rcond=None)[0]
            out[k][test]=M[test]@coef
        for k,ix in ids.items():
            pred=curves[ix,:]
            winner=ix[np.argmin(rmse(pred[:,train]-y[train]))]
            out[k][test]=curves[winner,test]
            fold[k]=info[winner]['name']
            if k=='grid':fold['theta']=info[winner]['theta']
        fold['errors']={k:float(rmse(v[test]-y[test])) for k,v in out.items()}
        splits.append(fold)
    assert all(np.isfinite(v).all() for v in out.values())
    cost={k:float(rmse(v-y)) for k,v in out.items()}
    best=min(designs,key=cost.get)
    return dict(folds=splits,rmse=cost,empirical_winner=best,
                gain=1-cost['grid']/cost[best],passes=cost['grid']<=.95*cost[best],
                range=[min(f['theta'] for f in splits),max(f['theta'] for f in splits)])


def primary():
    responses,digest=observed()
    y=responses[11.46]
    all_info,Y=stack(official())
    info=[x for x in all_info if x['eligible']]
    strict=[i for i,z in enumerate(info) if z['strict']]
    scores={name:rank(info,z,y) for name,z in zip(METHODS,Y)}
    scores['strict']=rank([info[i] for i in strict],Y[0,strict],y)
    scores['gain_offset']=rank(info,Y[0],y,gain=True)
    temps={str(t):rank(info,Y[0],v)['best'] for t,v in responses.items()}
    result=dict(source_sha256=digest,protocol_sha256=hashfile(Path(__file__).with_name('ZHANG.md')),
                counts=dict(all=len(all_info),eligible=len(info),strict=len(strict),
                            rejected_filling_rows=sum(v['rejected'] for v in all_info)),
                scores=scores,temperatures=temps,blocked=blocked(info,Y[0],y),
                prediction=scores['corrected']['best'],units=dict(theta='degrees',rmse='meV'))
    return result,all_info


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    res,screen=primary()
    write(a.out/'forecast.json',res)
    write(a.out/'eligibility.json',screen)
    print(res['counts'],res['prediction'])
    print(res['blocked']['rmse'])
