from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from comun import read,write,sha,fingerprint,code_hash,verify_manifest
from entrenar import stores,fit,predict

def guard(prepared,cfg,run,technical=False):
    prepared=Path(prepared);run=Path(run);run.mkdir(parents=True,exist_ok=True)
    prep=read(prepared/'preparation.json')
    if prep.get('training_target_origin')!='synthetic' or prep.get('real_targets_in_training') is not False:raise ValueError('Corpus no permitido')
    prereg=read(Path(__file__).parent/'reports/preregistration.json')
    if prereg['protocol_sha256']!=fingerprint(cfg):raise ValueError('Protocolo distinto del registrado')
    data_signature=verify_manifest(prepared)
    signature=fingerprint(dict(code=code_hash(),cfg=cfg,data=data_signature,technical=technical))
    path=run/'experiment.json'
    if path.exists() and read(path)['signature']!=signature:raise ValueError('RUN_ID ya usado con otro código/dataset/configuración')
    write(path,dict(signature=signature,code=code_hash(),cfg=cfg,data=data_signature,technical=technical,real_bonds_used_for_training=False,preregistration=prereg))
    return signature

def run_comparison(prepared,cfg,run,technical=False):
    """No recibe ni abre la carpeta de evaluación real."""
    prepared=Path(prepared);run=Path(run);signature=guard(prepared,cfg,run,technical)
    results=[]
    for mid in cfg['real_ids']:
        train=stores(sorted((prepared/'synthetic'/mid/'train').iterdir()),True)
        valid=stores(sorted((prepared/'synthetic'/mid/'validation').iterdir()),True)
        held=stores([prepared/'real'/mid],False);heldkey=next(iter(held))
        for variant in cfg['variants']:
            ensemble=None
            for seed in cfg['seeds']:
                out=run/'folds'/mid/variant/f'seed_{seed}'
                result=fit(train,valid,variant,cfg,out,seed,technical)
                p=predict(out/'best.pt',held,technical,cfg['training']['batch_size'])[heldkey]
                np.save(out/'heldout_probabilities.npy',p)
                ensemble=p.copy() if ensemble is None else ensemble+p
                results.append(dict(movie_id=mid,seed=seed,**result))
                write(run/'training_results.json',results)
            dest=run/'predictions'/mid;dest.mkdir(parents=True,exist_ok=True)
            np.save(dest/f'{variant}.npy',ensemble/len(cfg['seeds']))
        # Keys and untrained baseline are frozen alongside all model predictions.
        np.save(run/'predictions'/mid/'A0.npy',np.asarray(held[heldkey]['P']))
        keys=pd.read_parquet(prepared/'real'/mid/'keys.parquet');keys.to_parquet(run/'predictions'/mid/'keys.parquet',index=False)
    files={str(p.relative_to(run)):sha(p) for p in sorted((run/'predictions').rglob('*')) if p.is_file()}
    write(run/'predictions_frozen.json',dict(experiment_signature=signature,files=files,signature=fingerprint(files),real_labels_opened=False))
    return pd.DataFrame([{k:r[k] for k in ['movie_id','variant','seed','best_epoch','epochs_completed','best_synthetic_accuracy']} for r in results])

def train_final(prepared,cfg,run,technical=False):
    prepared=Path(prepared);run=Path(run);guard(prepared,cfg,run,technical)
    decision=read(run/'evaluation/decision.json')
    if not decision['accepted']:
        print('A3 rechazado: no se entrena modelo final; entrega mantiene v5.',flush=True);return []
    all_folders=sorted(p for p in (prepared/'synthetic').glob('*/*/*') if p.is_dir())
    train=stores(all_folders,True);results=read(run/'training_results.json')
    epochs=max(1,int(round(np.median([x['best_epoch'] for x in results if x['variant']=='A3']))))
    models=[]
    for seed in cfg['seeds']:
        out=run/'final'/f'seed_{seed}'
        fit(train,{},'A3',cfg,out,seed,technical,fixed_epochs=epochs)
        models.append(str((out/'best.pt').relative_to(run)))
    write(run/'final/models.json',dict(checkpoints=models,epochs=epochs,target_origin='synthetic',accepted_in_development=True,independent_test=False))
    return models

def package_review(run):
    run=Path(run);dest=run/'resultados_para_analizar.zip';tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(run.rglob('*')):
            if not p.is_file() or p in [dest,tmp] or p.name in ['last.pt','last.previous.pt']:continue
            rel=p.relative_to(run)
            if rel.parts[0]=='export' and 'bonds' in rel.parts:continue
            if p.suffix in ['.json','.csv','.png','.npy','.parquet','.pt']:z.write(p,rel.as_posix())
    tmp.replace(dest);return dest
