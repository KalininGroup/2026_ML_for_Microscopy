"""Posteriores de entrega a partir de JSON COMPLETOS originales, sin reentrenar v5."""
from pathlib import Path
import numpy as np
import pandas as pd
from comun import read,sha
from posteriores_v5 import upstream,from_frame,full_posterior,POSITION_COLUMNS
from rasgos import save_domain

def prepare(repo,data_root,full_params,output,only_ids=None):
    repo=Path(repo);data_root=Path(data_root);full_params=Path(full_params);output=Path(output);M=upstream(repo);records=[]
    for split in ['data','test']:
        mv=pd.read_csv(data_root/split/'movies.csv')
        for row in mv.to_dict('records'):
            mid=row['movie_id']
            if only_ids and mid not in only_ids:continue
            path=full_params/split/'params'/f'{mid}.json'
            if not path.exists():records.append(dict(movie_id=mid,ready=False,reason='missing_full_parameter_json'));continue
            p=read(path)
            if p['N']!=6 or not np.isclose(row['dt_s'],1):continue
            source=data_root/split/'tracks'/f'{mid}.parquet';frame=pd.read_parquet(source,columns=POSITION_COLUMNS);frame,d=from_frame(frame,int(row['n_frames']),M)
            th={k:p[k] for k in M.CLAVES};full=full_posterior(d,6,th,np.array(p['pi']),float(row['dt_s']),np.unique(d['s']),M)
            save_domain(output/mid,frame,dict(**th,pi=p['pi'],dt_s=float(row['dt_s']),n_frames=int(row['n_frames'])),full,'real_unlabelled',extra=dict(input_sha256=sha(source),original_full_parameters_sha256=sha(path)))
            records.append(dict(movie_id=mid,ready=True))
    return pd.DataFrame(records)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--data',required=True);p.add_argument('--full-params',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();print(prepare(a.repo,a.data,a.full_params,a.out).to_string(index=False))
