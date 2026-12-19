"""Entrega nueva: constantes byte a byte de v5; fallback conservador por película.

No modifica ninguna entrega anterior. Los posteriores de inferencia deben
prepararse explícitamente; que A3 pase el gate no habilita ruido test desconocido.
"""
from pathlib import Path
import shutil
import zipfile
import numpy as np
import pandas as pd
from comun import read,write,sha
from metricas import decode

def export(repo,data_root,run,cfg,destination,inference_prepared=None,test_eligibility=None,technical=False):
    repo=Path(repo);data_root=Path(data_root);run=Path(run);destination=Path(destination)
    if destination.exists() and any(destination.iterdir()):raise ValueError('Usa una carpeta de entrega nueva y vacía')
    destination.mkdir(parents=True,exist_ok=True);(destination/'bonds').mkdir(exist_ok=True)
    decision=read(run/'evaluation/decision.json');accepted=decision['accepted'];candidate={};reasons={};metadata=[]
    eligibility=read(test_eligibility) if test_eligibility else {}
    for split in ['data','test']:
        mv=pd.read_csv(data_root/split/'movies.csv')
        params=pd.read_csv(repo/f'v5_hmm/resultados/params_{split}.csv').set_index('movie_id')
        for row in mv.to_dict('records'):
            mid=row['movie_id'];condition=row.get('condition_id');reason=[]
            if not accepted:reason.append('quality_gate_failed')
            if int(params.loc[mid,'n_binders'])!=6:reason.append('N_not_6')
            if not np.isclose(float(row['dt_s']),1.):reason.append('dt_not_1')
            if split=='data' and condition not in cfg['export']['eligible_conditions']:reason.append('condition_out_of_domain')
            if split=='test' and float(eligibility.get(mid,0))<cfg['export']['test_eligible_probability']:reason.append('test_noise_or_eligibility_unknown')
            folder=Path(inference_prepared)/mid if inference_prepared else None
            if not reason and (folder is None or not (folder/'meta.json').exists()):reason.append('full_posterior_not_prepared')
            if not reason:
                from entrenar import stores,predict
                store=stores([folder]);key=next(iter(store));meta=store[key]['meta']
                if meta['origin']!='real_unlabelled':raise ValueError('Entrada de inferencia no válida')
                path=data_root/split/'tracks'/f'{mid}.parquet'
                if meta.get('input_sha256')!=sha(path):raise ValueError(f'Datos de inferencia distintos: {mid}')
                models=read(run/'final/models.json')['checkpoints'];p=None
                for checkpoint in models:
                    q=predict(run/checkpoint,store,technical,cfg['training']['batch_size'])[key];p=q if p is None else p+q
                p/=len(models);keys=pd.read_parquet(folder/'keys.parquet')
                baseline=decode(np.asarray(store[key]['P']));pred=decode(p)
                candidate[mid]=dict(keys=keys,pred=pred,shift_sum=float((pred-baseline).sum()),positions=len(pred),group=condition if condition else mid)
            reasons[mid]=reason;metadata.append(dict(**row,split=split,N=int(params.loc[mid,'n_binders'])))
    sums={}
    for v in candidate.values():
        a=sums.setdefault(v['group'],[0.,0]);a[0]+=v['shift_sum'];a[1]+=v['positions']
    blocked={group for group,(shift,n) in sums.items() if group not in ['C06','C09','C12'] and abs(shift/n)>decision['mean_shift_limit']}
    records=[]
    for split in ['data','test']:
        zpath=repo/f'results_data/v5_hmm/bonds_{split}.zip'
        with zipfile.ZipFile(zpath) as z:
            names={Path(n).stem:n for n in z.namelist() if n.endswith('.csv')}
            for row in [r for r in metadata if r['split']==split]:
                mid=row['movie_id'];out=destination/'bonds'/f'{mid}.csv';reason=reasons[mid]
                if mid in candidate and candidate[mid]['group'] in blocked:reason.append('unlabelled_condition_mean_shift')
                if reason or mid not in candidate:
                    out.write_bytes(z.read(names[mid]));source='v5'
                else:
                    c=candidate[mid];c['keys'].assign(bonds=c['pred']).to_csv(out,index=False);source='v6_A3'
                b=pd.read_csv(out);expected=pd.read_parquet(data_root/split/'tracks'/f'{mid}.parquet',columns=['track_id','frame']).sort_values(['track_id','frame']).reset_index(drop=True)
                actual=b.sort_values(['track_id','frame']).reset_index(drop=True)
                if b.duplicated(['track_id','frame']).any() or len(b)!=len(expected) or not np.array_equal(actual[['track_id','frame']].to_numpy(),expected.to_numpy()) or not b.bonds.between(1,row['N']).all():raise ValueError(f'Cobertura/rango inválido: {mid}')
                records.append(dict(movie_id=mid,split=split,positions=len(b),source=source,reasons=';'.join(reason),sha256=sha(out)))
        src=repo/f'v5_hmm/resultados/params_{split}.csv';dst=destination/f'params_{split}.csv';shutil.copy2(src,dst)
        assert sha(src)==sha(dst)
    pd.DataFrame(records).to_csv(destination/'model_by_movie.csv',index=False)
    write(destination/'coverage.json',dict(movies=len(records),positions=sum(r['positions'] for r in records),parameters_unchanged=True,complete_bonds=len(records)==150,scientific_scope='Parámetros heredados de v5, incluyendo reparto heurístico de koff/kdig'))
    return destination

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--prepared',type=Path);p.add_argument('--test-eligibility',type=Path)
    a=p.parse_args();export(a.repo,a.data,a.run,read(Path(__file__).parent/'configs/protocolo.json'),a.out,a.prepared,a.test_eligibility)
