"""Upper-tail Monte Carlo ranks for separate template hypotheses and their finite union."""
import numpy as np
import argparse, json, hashlib
from pathlib import Path
from simulate import N,SEED,BATCH,save,digest,Library
from simulate_grid import codes

SLACK=1.e-5


def ranks(simulated,observed,slack=SLACK):
    # Rows are materials. One row of observed per measured or control map.
    assert simulated.ndim==2 and simulated.shape==(86,N) and observed.shape[1]==86
    assert np.isfinite(simulated).all() and np.isfinite(observed).all()
    scores=np.empty_like(observed,dtype=float)
    for k,row in enumerate(simulated):
        below=np.searchsorted(np.sort(row),observed[:,k].astype(float)-slack,side='left')
        scores[:,k]=(N+1.-below)/(N+1.)
    return scores


def outcome(values):
    p=float(np.max(values))
    return dict(p_max=p,bonferroni_p=min(4*p,1.),exceeds=int(round(p*(N+1)))-1,
                n_compatible=int((values>.05).sum()),n_compatible_familywise=int((values>.05/4).sum()),
                all_rejected=bool(p<=.05/4),per_material=values.tolist())


def real(root,f,names,tag):
    rows=[]
    for k in range(86):
        d=json.loads((root/('fov%d_%03d.json'%(f,k))).read_text())
        assert d['k']==k and d['fov']==f and d['template']==names[k] and d['code']==tag
        assert d['seed']==SEED and d['batch']==BATCH and d['size']==N and d['real_diff']<SLACK
        rows.append(d)
    sim={key:np.array([d[key] for d in rows],float) for key in ('M','S')}
    obs=np.array([d['observed'] for d in rows],float)[None,:]
    result=dict(panel=rows[0]['name'],n=N,n_materials=len(rows),slack=SLACK,
              real_min=float(obs.min()),real_max=float(obs.max()),real_by_material=obs[0].tolist(),
              numerical_error=max(d['real_diff'] for d in rows),
              clipped=int(sum(np.count_nonzero(d['clipped']) for d in rows)),
              clipped_nodes=int(sum(np.count_nonzero(d['nodeclipped']) for d in rows)),
              maxgap=max(max(d['maxgap']) for d in rows))
    p={k:ranks(v,obs)[0] for k,v in sim.items()}
    for key,v in sim.items():
        result[key]=dict(**outcome(p[key]),raw_p_max=float(ranks(v,obs,0.).max()),
                         median=float(np.median(v)),minimum=float(v.min()),maximum=float(v.max()),
                         max_surplus=float(np.max(v-obs.T)))
    result['union']=outcome(np.maximum(p['M'],p['S']))
    return sim,result


def controls(root,pred,stage,f,sim):
    loss=[];idx=[];tags=[];render=[]
    for r in range(4):
        path=root/stage/('fov%d/r%03d.json'%(f,r))
        d=json.loads(path.read_text())
        assert d['stage']==stage and d['fov']==f and d['rep']==r
        with np.load(pred/stage/('fov%d/r%03d_physical.npz'%(f,r)),allow_pickle=False) as rec:
            assert str(rec['input_sha'])==d['sha256']
            loss.append(rec['loss'].astype(float))
        idx.extend(v[0] for v in d['jobs'])
        tags.extend(v[1] for v in d['jobs'])
        render.extend(v[2] for v in d['jobs'])
    obs=np.concatenate(loss)
    assert len(idx)==len(obs)==(2064 if stage=='test' else 568)
    y=np.array(idx);tags=np.array(tags);render=np.array(render)
    def summary(P,m):
        out=P[m]
        sizes=(out>.05).sum(1)
        result=dict(n=len(out),empty=int(sum(sizes==0)),single=int(sum(sizes==1)),
                    size_mean=float(sizes.mean()),size_median=float(np.median(sizes)),
                    empty_strict=int(sum(out.max(1)<=.05/4)))
        if stage=='test':
            p=out[np.arange(len(out)),y[m]]
            result.update(retained=int(sum(p>.05)),retained_strict=int(sum(p>.05/4)))
        return result
    variants={k:ranks(v,obs) for k,v in sim.items()}
    variants['union']=np.maximum(variants['M'],variants['S'])
    masks={'all':np.ones(len(obs),bool)}
    for arm in sorted(set(tags)):
        masks[arm]=tags==arm
        for mode in ('nearest','linear'):masks[arm+'_'+mode]=(tags==arm)&(render==mode)
    if stage=='test':masks['all_shifted']=tags!='unaltered'
    return {key:{mode:summary(v,m) for mode,m in masks.items()} for key,v in variants.items()}


def main():
    p=argparse.ArgumentParser()
    for k in ('scores','out','root','pred'):p.add_argument('--'+k,type=Path,required=k in ('scores','out'))
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    tag=codes()
    names=Library().names
    panels=[];refs={}
    for f in range(4):
        sim,rec=real(a.scores,f,names,tag)
        print(f,rec['panel'],round(rec['real_min'],4),[(k,round(rec[k]['maximum'],4),rec[k]['p_max']) for k in ('M','S')],rec['union']['n_compatible'],flush=True)
        panels.append(rec)
        if f in (0,3) and a.root and a.pred:
            for stage in ('test','physics'):
                d=controls(a.root,a.pred,stage,f,sim)
                print(stage,f,d['union']['unaltered'])
                refs[stage+'_fov%d'%f]=d
    save(a.out/'summary.json',dict(seed=SEED,version=tag,names=names,results=panels))
    if refs:save(a.out/'controls.json',refs)


if __name__=='__main__':main()
