"""Local-only sum scores for the two Xiao/Zondiner panels. See TRANSFER_MU.md.
J. Xiao and S. Ilani, Weizmann Institute, provided these data for MIC Hackathon 3.
No traces, reconstructions or predicted vectors are saved.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'holdout'))
from response import X,hashfile,rank,blocked,folds,render,rmse
from paired_response import load,read_all
PANELS={'mu_0p98deg.npz':'1121549eb9fad7163b82267fdf776514ac045bc98c8e47b2dec742abe12b1ebf',
        'mu_1p13deg.npz':'396c26fe983c59f25dff7ff17c49f83e49118b258606de578596e79c2e1c955f'}

def profile(x,y,sign):
    u,index,n=np.unique(sign*x,return_inverse=True,return_counts=True)
    v=sign*np.bincount(index,weights=y)/n
    assert u[0]<=0 and u[-1]>=3.5
    ok=(u[:-1]<3.5)&(u[1:]>0)
    assert np.diff(u)[ok].max()<=.1+1e-10
    z=np.interp(X,u,v)
    return z[1:]-z[0]

def read(path):
    assert hashfile(path)==PANELS[path.name]
    with np.load(path,allow_pickle=False) as t:
        x=np.asarray(t['nu'],float).ravel()
        y=np.asarray(t['mu_meV'],float).ravel()
    assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    pos,neg=(profile(x,y,i) for i in [1,-1])
    return dict(positive=pos,reflected=neg,odd=(pos+neg)/2)

def extra(root,T):
    records={}
    for f in sorted(root.glob('*/finished.json')):
        r=json.loads(f.read_text())
        name='outer_%03d_%02d_%d'%(round(100*r['theta']),r['eps'],round(10*r['w0w1']))
        assert name not in records
        records[name]=load(f.parent,dict(r,name=name),T)
    assert len(records)==60
    return records

def eligible(lib,mode='eligible'):
    out={}
    for name in sorted(lib):
        info,w=render(lib[name])
        if info[mode]:out[name]=info,w[0]
    return out

def predict(data,y,primary=False,gain=False):
    info,curves=zip(*data.values())
    curves=np.array(curves)
    assert curves.shape[1:]==(35,) and y.shape==(35,)
    fit=rank(info,curves,y,gain=gain)
    result=dict(n=len(data),theta=fit['best']['theta'],eps=fit['best']['eps'],
                ratio=fit['best']['w0w1'],rmse=fit['best']['rmse'],margin=fit['margin'])
    if primary:
        b=blocked(info,curves,y)
        result['heldout']=dict(rmse=b['rmse'],best_control=b['empirical_winner'],gain=b['gain'],passes=b['passes'],angle_range=b['range'])
        held=0.
        for (train,test),fold in zip(folds(),b['folds']):
            pick=min(range(len(info)),key=lambda i:sum((float(q)-float(p))**2 for q,p in zip(curves[i,train],y[train])))
            assert info[pick]['name']==fold['grid']
            held+=sum((curves[pick,test]-y[test])**2)
        assert abs(b['rmse']['grid']-np.sqrt(held/35))<1e-10
        bins=np.random.default_rng(912661).integers(0,7,(2000,7))
        loss=((curves-y)**2).reshape(len(curves),7,5).sum(-1)
        ix=loss[:,bins].sum(-1).argmin(0)
        angles,freq=np.unique([info[i]['theta'] for i in ix],return_counts=True)
        result['block_histogram']={f'{a:.2f}':int(n) for a,n in zip(angles,freq)}
    return result

def verify(data):
    info,curves=zip(*data.values())
    curves=np.stack(curves)
    for i,y in enumerate(curves):
        r=rank(info,curves,y)['best']
        assert r['name']==info[i]['name'] and r['rmse']==0.
    return len(info)

def summarize(rows,ref):
    z=np.array([r['theta'] for r in rows])
    err=abs(np.rint(z*100).astype(int)-ref)
    return dict(panels=rows,difference=round(float(z[1]-z[0]),6),ordered=bool(z[1]>z[0]),
                mae=float(err.mean()/100.),absolute_errors=(err/100.).tolist(),
                angles_pass=bool((err<=2).all() and (err<abs(105-ref)).all() and err.mean()<abs(105-ref).mean()))

def measure(a):
    orig=read_all(a.grid)
    low,warm=({k:p[i] for k,p in orig.items()} for i in [0,1])
    full=warm|extra(a.outer,11.6)
    assert len(full)==146
    pool=eligible(full)
    tables={'primary':pool,'warm_inner':eligible(warm),'cool_inner':eligible(low),
            'strict':eligible(full,'strict'),'reflected':pool,'odd':pool,'gain':pool}
    if a.cold:
        other=low|extra(a.cold,6.)
        assert len(other)==146
        co=eligible(other)
        shared=sorted(pool.keys()&co.keys())
        tables.update(cool=co,cool_strict=eligible(other,'strict'),
                      cool_common={k:co[k] for k in shared},warm_common={k:pool[k] for k in shared})
    checks=verify(pool)
    rows={k:[] for k in tables}
    for path in PANELS:
        views=read(a.input/'experiment'/'xiao2026'/path)
        for k,lib in tables.items():
            rows[k].append(predict(lib,views.get(k,views['positive']),k=='primary',k=='gain'))
    # No label information is passed to the fit or to block selection.
    ref=np.array([98,113])
    out={k:summarize(x,ref) for k,x in rows.items()}
    out['reference']=(ref/100.).tolist()
    out['fixed_mae']=float(abs(105-ref).mean()/100)
    out['exact_controls']=checks
    out['positive']=out['primary']['angles_pass'] and all(z['heldout']['passes'] for z in rows['primary'])
    if a.compare:
        old=json.loads(a.compare.read_text())
        assert all(out[k]==v for k,v in old.items())
    print('Exact identities',checks,'passes',out['positive'])
    for k in rows: print(k,rows[k][0]['n'],[x['theta'] for x in rows[k]],out[k]['mae'])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('input','grid','outer','out','cold','compare'):
        p.add_argument('--'+k,type=Path,required=k not in ('cold','compare'))
    measure(p.parse_args())
