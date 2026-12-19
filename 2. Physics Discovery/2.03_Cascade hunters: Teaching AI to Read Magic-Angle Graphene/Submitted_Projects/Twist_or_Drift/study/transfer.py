"""Exploratory solver transfer test. See EXTERNAL_PROTOCOL.md for design and limitations."""
from pathlib import Path
import argparse, sys, json, csv, hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chreal.library import Library, add_run, add_qmc
from chreal.engine import Search
from cascade_hunters._pseudoexp import TheoryCascade
from pairs import draw, simulate, axes, REGIMES
from continuous import audit_extent, interpolate
from acquisition import cut
from profile_gate import profile,search
from decision import paired_scores
from generate_profiles import utc, write, array_hash
from statistics_pairs import auc,aggregate,tune,fit_rule,apply_rule
from analyze_factorial import train_dir

FIELDS=['zoom','bias33']
DRIFTS=list(REGIMES)+['registration']
METHODS=['free','shared','adaptive','locked','nominal','logistic']
REPEATS={'null':96,'midpoints':24}
SEEDS={'null':9151731,'midpoints':9151732}

def solution(lib,folder,a):
    path=folder/('ipt_%03d_60_80.npz'%a)
    if a==105 and not path.exists():path=folder/'ipt_105_60_08.npz'
    return add_run(lib,path,'ipt%03d'%a,a/100.,6.,.8)

def truth(task,lib,folder,mode):
    extra=Library(names=[])
    if task=='null':
        add_qmc(extra);solution(extra,folder,105)
        for t in (1.04,1.06):
            ids=np.flatnonzero(np.isclose(lib.labels(),[t,6,.8]).all(axis=1))
            assert len(ids)==1
            extra.items.append(lib.items[ids[0]])
        keys=['qmc','ipt105','ipt104','ipt106']
        schedules=[(j,j) for j in range(len(extra))]
        nodes=np.arange(-38,39)/10.
    else:
        for i in [101,103,105,107,109]:solution(extra,folder,i)
        keys=extra.names
        schedules=[(i,i+1) for i in range(4)]+[(i+1,i) for i in range(4)]
        nodes=np.array(sorted(set.intersection(*(set(np.round(s['nu'],7)) for s in extra.items))))
    items=[]
    for j in range(len(extra)):
        it=extra.cascade(j)
        if mode=='common':
            assert np.all(np.diff(nodes)>0) and len(nodes)>50
            assert it.nu.min()<=nodes.min()+1e-8 and it.nu.max()>=nodes.max()-1e-8
            af,ac=interpolate(it,nodes)
            if task=='midpoints':
                ii=np.abs(it.nu[:,None]-nodes[None,:]).argmin(0)
                np.testing.assert_allclose(it.nu[ii],nodes,atol=1.e-7)
                af,ac=it.Af[ii],it.Ac[ii]
            it=TheoryCascade(it.w,nodes,af,ac,it.meta)
        items.append(it)
    return items,keys,schedules

def sample(task,mode,items,keys,plans,start,stop):
    survey=[];target=[];meta=[]
    for n,(i,j) in enumerate(plans):
        for rep in range(start,stop):
            block=len(survey)
            # Same random numbers for each solver in the paired null control.
            rng=np.random.default_rng(np.random.SeedSequence([SEEDS[task],rep,0 if task=='null' else n+1]))
            v0=rng.uniform(-.375,.375);gain=rng.uniform(-.015,.015)
            sv,sg=rng.choice([-1.,1.],size=2)
            p0,p1=draw(rng),draw(rng)
            if task=='null':
                for p in (p0,p1):p.update(r_cf=1.,T_exp=11.6)
            p0.update(V_cnp=v0,dV_per_nu=9.5*(1+gain))
            seed0,seed1=(int(k) for k in rng.integers(1,2**32-1,size=2))
            survey.append(simulate(items[i],p0,'wide',seed0,True))
            for drift in DRIFTS:
                if drift=='registration':
                    # g_A = c + slope*(g_B-c) + offset. Solve for g_B(nu).
                    c,slope,offset=-24.,.88,1.1
                    p1.update(V_cnp=(v0-offset-c*(1-slope))/slope,dV_per_nu=p0['dV_per_nu']/slope)
                    link=c+slope*(axes('zoom')[1]-c)+offset
                    np.testing.assert_allclose((link-v0)/p0['dV_per_nu'],(axes('zoom')[1]-p1['V_cnp'])/p1['dV_per_nu'])
                else:
                    dv,dg=REGIMES[drift]
                    p1.update(V_cnp=v0+dv*sv, dV_per_nu=9.5*(1+gain+dg*sg))
                for y,k in enumerate([i] if i==j else [i,j]):
                    target.append(simulate(items[k],p1,'reservoir',seed1,True))
                    nout,gap=audit_extent(items[k],p1,axes('zoom')[1])
                    meta.append(dict(survey=keys[i],target=keys[k],alternate=keys[j],pair='-'.join(sorted((keys[i],keys[j]))),
                                     block=block,change=y,rep=rep,drift=drift,n_out=nout,max_gap=gap))
    return np.stack(survey),np.stack(target),meta

def calibration(lib,root,k):
    dev=aggregate(lib.labels(),train_dir(root,k),2)
    assert dev['config']['seed']==2631711 and dev['config']['stress']=='primary'
    group=np.flatnonzero(np.isclose(dev['groups'],[6.,.8]).all(1))
    assert len(group)==1
    return fit_rule(dev,group[0],tune(dev))

def fit(task,field,lib,X,devices):
    G=Search(*axes(field),0.,9.5,11.6,1.,r_cf=(1.,)) if task=='null' else search(field)
    out,info=profile(lib,G,X,devices=devices)
    info.update(input_sha256=array_hash(X),loss_sha256=array_hash(out))
    return out,info

def block(a,lib,mode,materials,start,stop,rules):
    fname=a.out/(a.task+'_'+mode+('_%03d_%03d.json'%(start,stop)))
    cfg=dict(task=a.task,seed=SEEDS[a.task],mode=mode,start=start,stop=stop,
             references=[dict(name=k,n_fill=len(t.nu),sha256=array_hash(np.r_[t.nu,t.w,t.Af.ravel(),t.Ac.ravel()]))
                         for k,t in zip(materials[1],materials[0])])
    if fname.exists():
        r=json.loads(fname.read_text())
        assert r['config']==cfg
        return r
    print(utc(),fname,'start',flush=True)
    X,Y,meta=sample(a.task,mode,*materials,start,stop)
    parent=np.array([row['block'] for row in meta])
    devices=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    S,src=fit(a.task,'wide',lib,X,devices)
    info=dict(config=cfg,survey=src,target={},metadata=meta,scores={})
    for field in FIELDS:
        T,inf=fit(a.task,field,lib,cut(Y,field),devices)
        A=paired_scores(S,T,parent,lib.labels())
        info['target'][field]=inf
        d=apply_rule(A,rules[field])
        info['scores'][field]={k:d[k].tolist() for k in METHODS}
        info['scores'][field].update({k:A[k].tolist() for k in ('source_loss','target_loss')})
    write(fname,info)
    print(utc(),fname,'done',len(meta),flush=True)
    return info

def group(y,z,mask,threshold):
    u=y[mask]; v=z[mask]
    null=v[u==0];pos=v[u==1]; n0=len(null);n1=len(pos)
    out=dict(n0=n0,n1=n1,false_zero=int((null>0).sum()),fpr_zero=float((null>0).mean()),
             false_dev=int((null>threshold).sum()),fpr_dev=float((null>threshold).mean()),
             cutoff=float(threshold),median_null=float(np.median(null)))
    if n1:
        out.update(true_zero=int((pos>0).sum()),tpr_zero=float((pos>0).mean()),
                   true_dev=int((pos>threshold).sum()),tpr_dev=float((pos>threshold).mean()),
                   auc=auc(u,v),median_alt=float(np.median(pos)))
    return out

def report(a,rows,rules,mode):
    meta=sum((r['metadata'] for r in rows),[])
    key='survey' if a.task=='null' else 'pair'
    lab=np.array([t[key] for t in meta]);drift=np.array([t['drift'] for t in meta])
    y=np.array([t['change'] for t in meta])
    assert len(y)==(20 if a.task=='null' else 80)*a.reps
    out=dict(task=a.task,mode=mode,seed=SEEDS[a.task],reps=a.reps,n=len(y),fields={},
             n_out=sum(t['n_out'] for t in meta),gap=max(t['max_gap'] for t in meta),references=rows[0]['config']['references'])
    for field in FIELDS:
        values={k:np.concatenate([r['scores'][field][k] for r in rows]) for k in rows[0]['scores'][field]}
        levels=sorted(set(lab)) + (['all'] if a.task=='midpoints' else [])
        part={}
        for level in levels:
            mask=lab==level if level!='all' else np.ones(len(lab),bool)
            part[level]={}
            for d in ['standard']+DRIFTS:
                ix=mask&((drift!='registration') if d=='standard' else (drift==d))
                res={m:group(y,values[m],ix,rules[field]['hi'][m]) for m in METHODS}
                for z in ('source_loss','target_loss'):res['median_'+z]=float(np.median(np.exp(values[z][ix])))
                part[level][d]=res
            val=part[level]['standard']
            print(mode,field,level,[(k,round(val[k]['fpr_zero'],4),round(val[k].get('auc',0),4)) for k in METHODS[:3]],flush=True)
        lam=rules[field]['lam']
        out['fields'][field]=dict(penalty=float(lam) if np.isfinite(lam) else 'hard',groups=part)
    write(a.out/(a.task+'_'+mode+'.json'),out)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True,help='Primary study working directory with two development blocks.')
    parser.add_argument('--offgrid',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--task',choices=list(REPEATS),required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    parser.add_argument('--modes',nargs='+',choices=['native','common'],default=['common','native'])
    parser.add_argument('--reps',type=int)
    parser.add_argument('--batch',type=int)
    a=parser.parse_args()
    a.reps=a.reps or REPEATS[a.task]
    a.batch=a.batch or (24 if a.task=='null' else 8)
    a.out.mkdir(exist_ok=True,parents=True)
    lib=Library();assert len(lib)==86
    rules={k:calibration(lib,a.root,k) for k in FIELDS}
    for mode in a.modes:
        materials=truth(a.task,lib,a.offgrid,mode)
        rows=[block(a,lib,mode,materials,i,min(a.reps,i+a.batch),rules) for i in range(0,a.reps,a.batch)]
        report(a,rows,rules,mode)
if __name__=='__main__':main()
