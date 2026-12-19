"""Nonlinear controls for the distinction between an angular and other perturbations."""
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from materials import FIELDS,dump,sha,load_blocks
from stats_origin import metrics,cut
import json,argparse,time

def read(f):return json.loads(f.read_text())

def training(folder,source,field):
    inputs=read(source/'train'/'complete.json')
    arrays=[]
    for j in range(0,96,4):
        stem=folder/('features_%03d'%j)
        data=stem.with_suffix('.npz')
        check=read(stem.with_suffix('.json'))
        assert check['hash']==sha(data)
        assert sorted(check['input'])==sorted(inputs)[j:j+4]
        assert all(inputs[k]==v for k,v in check['input'].items())
        with np.load(data,allow_pickle=False) as z:
            pfx=field+'_'
            arrays.append(dict(survey=z['survey'][z['row']],**{
                k[len(pfx):]:z[k] for k in z.files if k.startswith(pfx)}))
    table={k:np.concatenate([p[k] for p in arrays]) for k in arrays[0]}
    assert len(table['survey'])==23040
    return table

def held(a,stage,field):
    loc=a.fits/stage/(field+'.npz')
    checks=read(loc.with_suffix('.json'))
    assert sha(loc)==checks['hash']
    assert sha(a.root/stage/'complete.json')==checks['source_sha']
    meta,obs=load_blocks(a.root,stage,('render','origin'))
    src=np.array(meta['ordered_labels'])[obs['origin']].repeat(4,axis=0)
    family=100*src[:,1]+src[:,2]
    with np.load(loc,allow_pickle=False) as z:data=dict(z.items())
    data['survey']=data['survey'][data['row']]
    y=np.arange(len(src))%4
    return features(data),family,obs['render'].repeat(4),y

def features(z):
    C=z['cost']
    M=C[:,1,None]-C[:,[0,2,3]]
    costs=np.column_stack([C,M])
    l=lambda x:np.log(np.clip(x,1.e-10,None))
    single=l(z['matched'])[:,None]
    regs=np.column_stack([single,l(z['rigid_bias']),l(z['no_shear']),l(z['same_resolution']),
                          z['blur'],z['relative_gate'],z['relative_scale'],z['shift'],z['tip_shear']])
    raw=np.column_stack([costs,regs])
    P,Q=l(z['survey']),l(z['target'])
    surface=np.column_stack([raw,P,Q,Q-P,abs(Q-P)])
    assert np.isfinite(surface).all()
    return dict(residual=single,costs=costs,joint=raw,library=surface,linear=surface)

def compute(a):
    t0=time.perf_counter()
    a.out.mkdir(exist_ok=True,parents=True)
    choice={}
    clock={}
    for h,field in enumerate(FIELDS):
        F=features(training(a.train,a.root,field))
        labels=np.arange(len(F['joint']))%4==1
        Z,groups,render,y=held(a,'dev',field)
        summary={'native':{},'uniform':{}}
        controls={};scores={}
        for i,k in enumerate(F):
            if k=='linear':
                model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=4000,random_state=912410))
            else:
                model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=60,
                    early_stopping=False,learning_rate=.08,l2_regularization=1.,random_state=912410)
            model.fit(F[k],labels)
            controls[k]=model
            val=model.decision_function(Z[k]);scores[k]=val
            tau=cut(y[render==0],val[render==0])
            for j,s in enumerate(('native','uniform')):
                ix=render==j
                b=metrics(y[ix],val[ix],k,(field,s),tau,groups[ix])
                summary[s][k]=b
            print('dev',field,k,summary['native'][k]['macro']['all'],round(time.perf_counter()-t0,1),flush=True)
        cand=summary['native']
        which=max(cand,key=lambda key:cand[key]['macro']['all'])
        choice[field]=dict(picked=which,cuts={k:cand[k]['estimate']['cut'] for k in cand})
        if a.stage=='dev':
            dump(a.out/('dev_'+field+'.json'),summary)
            np.savez(a.out/('dev_'+field+'.npz'),**scores)
        else:
            assert read(a.out/'frozen.json')[field]==choice[field]
            with np.load(a.out/('dev_'+field+'.npz'),allow_pickle=False) as check:
                for k,v in scores.items():
                    np.testing.assert_allclose(check[k],v,rtol=0,atol=1.e-7)
            ZZ,gg,rr,yy=held(a,'test',field)
            truth={'native':{},'uniform':{}}
            forecasts={}
            for k,model in controls.items():
                score=model.decision_function(ZZ[k]);forecasts[k]=score
                for j,s in enumerate(('native','uniform')):
                    ix=rr==j
                    b=metrics(yy[ix],score[ix],k,(field,s),choice[field]['cuts'][k],gg[ix])
                    truth[s][k]=b
                print('test',field,k,truth['native'][k]['macro']['all'],flush=True)
            np.savez(a.out/('test_'+field+'.npz'),**forecasts)
            dump(a.out/('test_'+field+'.json'),truth)
    if a.stage=='dev':
        p=a.out/'frozen.json'
        if p.exists():assert read(p)==choice
        else:dump(p,choice)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','train','fits','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--stage',choices=['dev','test'],required=True)
    compute(p.parse_args())
