"""Preparación CPU: controles reales sin objetivos y corpus sintético independiente."""
from pathlib import Path
import argparse
import os
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from comun import ROOT,read,write,sha,fingerprint,manifest
from posteriores_v5 import reconstruct_control,upstream,fit_positions
from rasgos import save_domain
from simulador import simulate
from metricas import score,events,paired_bootstrap

def synthetic_task(task):
    repo,folder,profile,sc,seed,matched,source=task
    folder=Path(folder);signature=fingerprint(dict(profile=profile,simulation=sc,seed=seed,matched=matched,source=source,files={p:sha(ROOT/p) for p in ['simulador.py','posteriores_v5.py','rasgos.py']}))
    if (folder/'meta.json').exists():
        meta=read(folder/'meta.json')
        if meta.get('signature')!=signature:raise ValueError(f'Simulación cacheada incompatible: {folder}')
        return dict(folder=str(folder),positions=meta['positions'],converged=meta['params']['converged'])
    frame,y,initial,truth=simulate(pd.Series(profile),sc,seed,matched)
    M=upstream(repo)
    frame,d,params,full=fit_positions(frame,truth['n_frames'],1.,M,initial,max_steps=sc['fit_steps'])
    params.update(dt_s=1.,n_frames=truth['n_frames'])
    meta=save_domain(folder,frame,params,full,'synthetic',target=y,extra=dict(signature=signature,simulation=truth,profile_movie_id=source))
    return dict(folder=str(folder),positions=meta['positions'],converged=params['converged'])

def prepare(repo,data_root,output=ROOT,workers=2,quick=False):
    repo=Path(repo);data_root=Path(data_root);output=Path(output);cfg=read(ROOT/'configs/protocolo.json')
    if quick:
        raise ValueError('El corpus real usa el protocolo registrado; las pruebas técnicas tienen fixtures separados')
    prepared=output/'prepared';evaluation=output/'evaluation_only';reports=output/'reports'
    reports.mkdir(parents=True,exist_ok=True);evaluation.mkdir(parents=True,exist_ok=True)
    controls={};comparisons=[];source={}
    for mid in cfg['real_ids']:
        cache=output/'cache/control'/mid;p=reconstruct_control(repo,data_root,mid,cache)
        frame=pd.read_parquet(cache/'positions.parquet')
        full={k:np.load(cache/f'{k}.npy') for k in ['prob','local','escala']}
        save_domain(prepared/'real'/mid,frame,p,full,'real_unlabelled',extra=dict(input_sha256=p['input_sha256'],posterior_signature=p['signature']))
        # Evaluation branch only: these files are never passed to training.
        truth=pd.read_parquet(data_root/f'examples_bonds/tracks/{mid}.parquet',columns=['track_id','frame','bonds'])
        aligned=frame[['track_id','frame']].merge(truth,on=['track_id','frame'],validate='one_to_one',how='left')
        if aligned.bonds.isna().any() or len(aligned)!=len(truth):raise ValueError('Cobertura de verdad incorrecta')
        aligned.to_parquet(evaluation/f'{mid}.parquet',index=False)
        controls[mid]=score(aligned.bonds.to_numpy(),full['prob'])
        controls[mid]['events']=[events(aligned[['track_id','frame']],aligned.bonds.to_numpy(),full['prob'],tol) for tol in [0,1,2]]
        source[mid]=dict(input_sha256=p['input_sha256'],origin=p['origin'])
        print(f'Control {mid}: accuracy={controls[mid]["accuracy"]:.6f}',flush=True)
    n=sum(m['positions'] for m in controls.values());accuracy=sum(m['positions']*m['accuracy'] for m in controls.values())/n;mae=sum(m['positions']*m['mae'] for m in controls.values())/n
    ref=cfg['reference'];baseline_pass=abs(accuracy-ref['accuracy'])<=ref['max_accuracy_deviation'] and abs(mae-ref['mae'])<=ref['max_mae_deviation']
    write(reports/'control_v5.json',dict(movies=controls,accuracy=accuracy,mae=mae,reference=ref,reference_reproduced_within_tolerance=baseline_pass,source=source,interpretation='pi reconstruida con posiciones cuando falta el JSON original; no es igualdad bit a bit con una entrega ausente'))
    if not baseline_pass:raise RuntimeError('El control reconstruido no concuerda con el publicado. No se genera entrenamiento; revisar reports/control_v5.json.')
    mv=pd.read_csv(data_root/'data/movies.csv');conditions=pd.read_csv(data_root/'conditions.csv')
    eligible=set(cfg['export']['eligible_conditions']);ids=set(mv.loc[mv.condition_id.isin(eligible),'movie_id'])
    raw=pd.read_csv(repo/'v5_hmm/resultados/estimaciones_crudas_v5.csv')
    profiles=raw[(raw.conjunto=='data')&raw.movie_id.isin(ids)&(raw.N==6)&np.isclose(raw.dt,1)&raw.convergio].reset_index(drop=True)
    if len(profiles)<10:raise ValueError('Faltan perfiles de posiciones sin etiquetas')
    profiles.to_csv(reports/'profiles_unlabelled.csv',index=False)
    tasks=[];sc=cfg['simulation'];rng=np.random.default_rng(sc['seed'])
    for fold,held in enumerate(cfg['real_ids']):
        for split,count in [('train',sc['train_domains']),('validation',sc['validation_domains'])]:
            for index in range(count):
                row=profiles.iloc[int(rng.integers(len(profiles)))];seed=sc['seed']+fold*100000+(0 if split=='train' else 50000)+index
                matched=index<int(round(count*sc['matched_fraction']))
                dest=prepared/'synthetic'/held/split/f'domain_{index:03d}'
                tasks.append((str(repo),str(dest),row.to_dict(),sc,seed,matched,str(row.movie_id)))
    records=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(synthetic_task,t) for t in tasks]
        for i,f in enumerate(as_completed(futures),1):
            record=f.result();records.append(record);print(f'Simulación {i}/{len(tasks)}: {record["positions"]:,} posiciones, converged={record["converged"]}',flush=True)
    pd.DataFrame(records).to_csv(reports/'synthetic_domains.csv',index=False)
    # Real feature directory intentionally has no y array, neither a bonds column.
    assert not list((prepared/'real').rglob('y*'))
    preparation=dict(real_targets_in_training=False,training_target_origin='synthetic',real_movies=cfg['real_ids'],profiles=len(profiles),synthetic_domains=len(records),synthetic_positions=sum(x['positions'] for x in records),protocol_sha256=sha(ROOT/'configs/protocolo.json'),baseline_reproduced=baseline_pass,source_dataset=str(data_root))
    write(prepared/'preparation.json',preparation);write(reports/'preparation.json',preparation)
    write(prepared/'manifest.json',manifest(prepared));write(evaluation/'manifest.json',manifest(evaluation))
    return preparation

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,default=ROOT.parents[1]);ap.add_argument('--data',type=Path,default=Path(os.environ.get('P1_DATOS','/path/to/Phage_tracking_kinetics_hackaton/public')));ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args();prepare(args.repo,args.data,workers=args.workers)
