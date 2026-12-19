"""Apertura de los bonds reales después de congelar todas las predicciones."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
from comun import read,write,sha,fingerprint,verify_manifest
from metricas import score,decode,events,paired_bootstrap,acceptance

def evaluate_run(run,evaluation,cfg):
    run=Path(run);evaluation=Path(evaluation);freeze=read(run/'predictions_frozen.json')
    if read(run/'experiment.json')['signature']!=freeze['experiment_signature']:raise ValueError('Experimento distinto al congelado')
    for name,digest in freeze['files'].items():
        if sha(run/name)!=digest:raise ValueError('Se alteraron predicciones después de congelar')
    evaluation_signature=verify_manifest(evaluation)
    out=run/'evaluation';out.mkdir(exist_ok=True)
    tables=[];by_state=[];event_rows=[];segments=[];all_scores={v:{} for v in ['A0']+cfg['variants']};bootstrap_inputs=[];mean_shifts={}
    official=Path(__file__).parent/'vendor/score.py'
    if official.exists():
        spec=importlib.util.spec_from_file_location('official_score',official);official_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(official_module)
    else:raise FileNotFoundError('Falta copia del score.py oficial')
    official_dir=out/'official';truth_dir=official_dir/'truth';truth_dir.mkdir(parents=True,exist_ok=True)
    for mid in cfg['real_ids']:
        pred_dir=run/'predictions'/mid;keys=pd.read_parquet(pred_dir/'keys.parquet')
        truth=pd.read_parquet(evaluation/f'{mid}.parquet')
        if keys.duplicated(['track_id','frame']).any() or truth.duplicated(['track_id','frame']).any():raise ValueError('Claves duplicadas')
        joined=keys.merge(truth,on=['track_id','frame'],validate='one_to_one',how='left')
        if len(joined)!=len(truth) or joined.bonds.isna().any():raise ValueError('Cobertura real no exacta')
        y=joined.bonds.to_numpy(dtype=int);joined.to_parquet(truth_dir/f'{mid}.parquet',index=False)
        p0=np.load(pred_dir/'A0.npy');p3=np.load(pred_dir/'A3.npy');bootstrap_inputs.append((mid,keys,y,p0,p3))
        mean_shifts[mid]=float(np.mean(decode(p3)-decode(p0)))
        for variant in ['A0']+cfg['variants']:
            p=np.load(pred_dir/f'{variant}.npy');s=score(y,p);all_scores[variant][mid]=s
            tables.append(dict(movie_id=mid,variant=variant,**{k:v for k,v in s.items() if not isinstance(v,list)}))
            for k in range(1,7):by_state.append(dict(movie_id=mid,variant=variant,k=k,positions=int((y==k).sum()),recall=s['recall'][k-1]))
            for tol in [0,1,2]:event_rows.append(dict(movie_id=mid,variant=variant,**events(keys,y,p,tol)))
            lengths=keys.groupby('track_id').frame.transform('size').to_numpy();gap=(keys.groupby('track_id').frame.diff()>1).to_numpy()
            for name,mask in [('after_gap',gap),('not_after_gap',~gap),('short_100',lengths<=100),('medium_101_1000',(lengths>100)&(lengths<=1000)),('long_gt1000',lengths>1000)]:
                if mask.any():segments.append(dict(movie_id=mid,variant=variant,segment=name,**{k:v for k,v in score(y[mask],p[mask]).items() if not isinstance(v,list)}))
            folder=official_dir/variant;folder.mkdir(exist_ok=True)
            keys.assign(bonds=decode(p)).to_parquet(folder/f'{mid}.parquet',index=False)
    official_rows=[]
    for variant in ['A0']+cfg['variants']:
        table=official_module.score_bonds(truth_dir,official_dir/variant);table['variant']=variant;official_rows.extend(table.to_dict('records'))
        for row in table.to_dict('records'):
            s=all_scores[variant][row['movie_id']]
            if row['answered']!=row['positions'] or not np.isclose(row['share_exact'],s['accuracy']) or not np.isclose(row['mean_abs_err'],s['mae']):raise AssertionError('Discrepancia con score.py oficial')
    boot=paired_bootstrap(bootstrap_inputs,cfg['acceptance']['bootstrap_replicates'],cfg['acceptance']['bootstrap_seed'])
    decision=acceptance(all_scores['A0'],all_scores['A3'],boot,cfg['acceptance'])
    decision.update(predictions_signature=freeze['signature'],evaluation_signature=evaluation_signature,mean_shift_limit=cfg['export']['mean_shift_factor']*max(abs(v) for v in mean_shifts.values()),mean_shifts=mean_shifts,interpretation='Desarrollo con supervisión sintética; etiquetas reales solo evaluación. No prueba independiente del diseño v5.')
    for name,values in [('metrics',tables),('by_state',by_state),('events',event_rows),('by_segment',segments),('bootstrap',boot),('official_score',official_rows)]:pd.DataFrame(values).to_csv(out/f'{name}.csv',index=False)
    write(out/'scores.json',all_scores);write(out/'decision.json',decision)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained');pd.DataFrame(tables).pivot(index='movie_id',columns='variant',values='accuracy').mul(100).plot.bar(ax=ax)
    ax.set(ylabel='Accuracy exacto (%)',xlabel='',title='Evaluación real después de congelar modelos');ax.tick_params(axis='x',rotation=0);fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    return decision,pd.DataFrame(tables)
