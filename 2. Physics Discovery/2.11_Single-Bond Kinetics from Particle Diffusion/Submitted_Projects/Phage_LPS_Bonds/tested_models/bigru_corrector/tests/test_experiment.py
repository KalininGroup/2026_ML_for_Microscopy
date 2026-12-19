from pathlib import Path
import copy
import json
import os
import numpy as np
import pandas as pd
import pytest
import torch
from comun import ROOT,read,write,manifest,fingerprint
from posteriores_v5 import upstream,from_frame,full_posterior
from rasgos import save_domain,make_features,load_domain
from entrenar import stores,references,normalizer,Windows,fit,checkpoint
from modelo import Corrector
from metricas import decode,paired_bootstrap,acceptance

torch.set_num_threads(1)
REPO=Path(os.environ.get('V6_SOURCE_REPO',str(ROOT.parents[1])))

def tiny_domain(folder,seed=0,origin='synthetic'):
    rng=np.random.default_rng(seed);n=36
    frame=pd.DataFrame(dict(track_id=np.repeat([1,2,3],12),frame=np.tile(np.arange(12),3),x_um=rng.normal(size=n).cumsum(),y_um=rng.normal(size=n).cumsum()))
    y=np.tile(np.arange(1,7),6);p=np.full((n,6),.04);p[np.arange(n),y-1]=.8
    params=dict(D_anchor=.6,off=.4,kon_c=.01,koff_kdig=.01,sigma_D=.15,dt_s=1.,n_frames=13)
    full=dict(prob=p,local=np.full((n,6),1/6),escala=np.ones(3))
    save_domain(folder,frame,params,full,origin,target=y if origin=='synthetic' else None)
    return frame,y,params,full

def config():
    cfg=copy.deepcopy(read(ROOT/'configs/protocolo.json'))
    cfg['model'].update(hidden=4,layers=2,core=8,halo=4)
    cfg['training'].update(max_epochs=2,patience=3,batch_size=4)
    cfg['seeds']=[7];cfg['acceptance']['bootstrap_replicates']=50
    return cfg

def test_accelerated_matches_every_original_statistic():
    M=upstream(REPO);rng=np.random.default_rng(8)
    frame=pd.DataFrame(dict(track_id=np.repeat([1,2],10),frame=np.tile(np.array([0,1,2,4,5,6,7,9,10,11]),2),x_um=rng.normal(size=20).cumsum(),y_um=rng.normal(size=20).cumsum()))
    frame,d=from_frame(frame,13,M);th=dict(D_anchor=.6,off=.4,kon_c=.02,koff_kdig=.01,sigma_D=.15);pi=np.array([.8,.1,.04,.03,.02,.01]);saltos=np.unique(d['s'])
    expected=M.paso_e(d,6,th,pi,1.,saltos)
    actual=full_posterior(d,6,th,pi,1.,saltos,M,True)
    for name in ['LL','X','E','P0','W','R','We']:
        np.testing.assert_allclose(actual[name],expected[name],rtol=1e-9,atol=1e-9,err_msg=name)
    final=M.paso_e(d,6,th,pi,1.,saltos,True)
    np.testing.assert_array_equal(actual['mediana'],final['mediana'])
    np.testing.assert_allclose(actual['escala'],final['escala'],atol=1e-10)

def test_features_ignore_real_bonds_and_outgoing_alignment(tmp_path):
    frame,y,params,full=tiny_domain(tmp_path/'d')
    x,_=make_features(frame,full['prob'],full['local'],full['escala'],params)
    changed=frame.assign(bonds=99)
    x2,_=make_features(changed,full['prob'],full['local'],full['escala'],params)
    np.testing.assert_array_equal(x,x2)
    assert x[11,0]==0 and x[11,1]==0 and x[12,11]==1
    with pytest.raises(ValueError):save_domain(tmp_path/'bad',frame,params,full,'real_unlabelled',target=y)

def test_zero_head_reproduces_base_and_real_target_guard(tmp_path):
    tiny_domain(tmp_path/'real',origin='real_unlabelled')
    with pytest.raises(ValueError):load_domain(tmp_path/'real',True)
    model=Corrector(27);x=torch.randn(2,27,30);p=torch.rand(2,6,30);p/=p.sum(1,keepdim=True)
    actual=model(x,p.log()).softmax(1)
    torch.testing.assert_close(actual,p,atol=1e-7,rtol=1e-6)

def test_windows_exact_coverage_without_crossing_tracks(tmp_path):
    tiny_domain(tmp_path/'train');s=stores([tmp_path/'train'],True);refs=references(s);cfg=config()
    ds=Windows(s,refs,normalizer(s,refs,'A3'),cfg['model'],targets=True);covered=[]
    for i,(mid,lo,hi,start,end) in enumerate(ds.items):
        x,base,y,_=ds[i];assert int(y.ne(-100).sum())==end-start
        covered.extend(range(start,end));assert lo<=start<end<=hi
    assert sorted(covered)==list(range(36))

def test_resume_exact_weights_and_epoch_zero(tmp_path):
    tiny_domain(tmp_path/'train',3);tiny_domain(tmp_path/'valid',4)
    train=stores([tmp_path/'train'],True);valid=stores([tmp_path/'valid'],True);cfg=config()
    fit(train,valid,'A3',cfg,tmp_path/'full',9,True)
    fit(train,valid,'A3',cfg,tmp_path/'resumed',9,True,stop_after=1)
    fit(train,valid,'A3',cfg,tmp_path/'resumed',9,True)
    a=checkpoint(tmp_path/'full/last.pt');b=checkpoint(tmp_path/'resumed/last.pt')
    for name in a['model']:torch.testing.assert_close(a['model'][name],b['model'][name],rtol=0,atol=0)
    assert read(tmp_path/'full/result.json')['target_origin']=='synthetic'
    assert read(tmp_path/'full/result.json')['best_epoch']==0

def test_bootstrap_identity_and_gate_rejects():
    keys=pd.DataFrame(dict(track_id=[1,1,2,2,3,3],frame=[0,1]*3));y=np.arange(1,7);p=np.eye(6)
    b=paired_bootstrap([('movie',keys,y,p,p)],50)
    assert b[-1]['ci_low']==b[-1]['ci_high']==0
    from metricas import score
    scores={'movie':score(y,p)}
    assert not acceptance(scores,scores,b,read(ROOT/'configs/protocolo.json')['acceptance'])['accepted']

def test_simulator_censoring_and_event_matching():
    from simulador import simulate
    from metricas import events
    profile=pd.Series(dict(D_anchor=.6,c=.4,kon_c=0.,koff_kdig=0.,sigma_D=.15))
    cfg=dict(max_steps=40,tracks_per_domain=8,gap_probability=0.)
    frame,y,_,meta=simulate(profile,cfg,123,True)
    ends=frame.groupby('track_id').frame.max()
    assert (ends>=meta['n_frames']-10).all()  # acquisition censoring != departure
    keys=pd.DataFrame(dict(track_id=[1]*6,frame=list(range(6))))
    truth=np.array([1,1,2,2,1,1]);pred=np.array([1,1,1,2,2,1]);p=np.eye(6)[pred-1]
    assert events(keys,truth,p,0)['tp']==0
    assert events(keys,truth,p,1)['tp']==2

def test_export_rejected_copies_v5_and_constants(tmp_path):
    import zipfile
    from armar_v6 import export
    from comun import sha
    repo=tmp_path/'repo';data=tmp_path/'data';run=tmp_path/'run'
    write(run/'evaluation/decision.json',dict(accepted=False,mean_shift_limit=0))
    for split,mid in [('data','movie1'),('test','movie2')]:
        folder=repo/'v5_hmm/resultados';folder.mkdir(parents=True,exist_ok=True)
        pd.DataFrame([dict(movie_id=mid,n_binders=6,kon=.01,koff=.01,kdig=0.,D_anchor=.5)]).to_csv(folder/f'params_{split}.csv',index=False)
        b=pd.DataFrame(dict(track_id=[1,1],frame=[0,1],bonds=[1,2]))
        with zipfile.ZipFile(folder/f'bonds_{split}.zip','w') as z:z.writestr(f'bonds/{mid}.csv',b.to_csv(index=False))
        (data/split/'tracks').mkdir(parents=True)
        b[['track_id','frame']].to_parquet(data/split/'tracks'/f'{mid}.parquet',index=False)
        pd.DataFrame([dict(movie_id=mid,dt_s=1.,condition_id='C09')]).to_csv(data/split/'movies.csv',index=False)
    dest=export(repo,data,run,read(ROOT/'configs/protocolo.json'),tmp_path/'export')
    table=pd.read_csv(dest/'model_by_movie.csv');assert set(table.source)=={'v5'}
    for split in ['data','test']:assert sha(dest/f'params_{split}.csv')==sha(repo/f'v5_hmm/resultados/params_{split}.csv')

def make_fixture(base):
    cfg=config();prepared=base/'prepared';evaluation=base/'evaluation'
    for i,mid in enumerate(cfg['real_ids']):
        tiny_domain(prepared/'synthetic'/mid/'train/d0',i)
        tiny_domain(prepared/'synthetic'/mid/'validation/d0',i+10)
        frame,y,_,_=tiny_domain(prepared/'real'/mid,i+20,'real_unlabelled')
        evaluation.mkdir(exist_ok=True);frame[['track_id','frame']].assign(bonds=y).to_parquet(evaluation/f'{mid}.parquet',index=False)
    write(prepared/'preparation.json',dict(training_target_origin='synthetic',real_targets_in_training=False))
    write(prepared/'manifest.json',manifest(prepared));write(evaluation/'manifest.json',manifest(evaluation))
    return cfg,prepared,evaluation

def test_pipeline_freezes_before_evaluation_and_fallback(tmp_path,monkeypatch):
    import pipeline
    from evaluar import evaluate_run
    cfg,prepared,evaluation=make_fixture(tmp_path)
    original=pipeline.read
    monkeypatch.setattr(pipeline,'read',lambda p:dict(protocol_sha256=fingerprint(cfg)) if Path(p).name=='preregistration.json' else original(p))
    run=tmp_path/'run';table=pipeline.run_comparison(prepared,cfg,run,True)
    assert len(table)==9 and not (run/'evaluation').exists()
    decision,metrics=evaluate_run(run,evaluation,cfg)
    assert not decision['accepted'];assert pipeline.train_final(prepared,cfg,run,True)==[]
    # Exercise the accepted branch only in this tiny fixture; no real decision altered.
    write(run/'evaluation/decision.json',dict(decision,accepted=True))
    models=pipeline.train_final(prepared,cfg,run,True)
    assert len(models)==len(cfg['seeds']) and all((run/p).exists() for p in models)
    assert pipeline.package_review(run).exists()
    np.save(run/'predictions'/cfg['real_ids'][0]/'A3.npy',np.zeros((36,6)))
    with pytest.raises(ValueError):evaluate_run(run,evaluation,cfg)
