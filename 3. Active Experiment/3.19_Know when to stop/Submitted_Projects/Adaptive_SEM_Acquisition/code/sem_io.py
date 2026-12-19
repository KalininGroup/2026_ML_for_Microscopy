from pathlib import Path
from itertools import combinations, product
import argparse, json, csv, sys
import numpy as np
import pandas as pd

def layout(root):
    root=Path(root)
    paths={}
    for p in root.rglob('*'):
        if not p.is_file(): continue
        for i,part in enumerate(p.parts):
            if part in ('result_1A','result_1B','result_2A','result_2B'):
                k='/'.join(p.parts[i:])
                if k in paths: raise ValueError('Duplicate path in input: '+k)
                paths[k]=p
                break
    if 'result_1A/D0/index.json' not in paths:
        if (root/'index.json').is_file():
            for p in root.rglob('*'):
                if p.is_file(): paths['result_1A/D0/'+p.relative_to(root).as_posix()]=p
        else: raise FileNotFoundError("Need all extracted parts with result_1A/D0, or point directly to data/processed.")
    idx=json.loads(paths['result_1A/D0/index.json'].read_text(encoding='utf-8-sig'))
    assert not idx['synthetic'] and len(idx['regions'])==12
    regs={r['roi']:r for r in idx['regions']}
    assert len(regs)==12 and len({r['specimen'] for r in regs.values()})==3
    return paths,regs

def label(paths,roi):
    x=np.load(paths[f'result_1A/D0/labels/{roi}.npy'],allow_pickle=False)
    assert x.shape==(1024,1024) and np.all((x==0)|(x==1))
    return x.astype(bool)
def cost(reg,v):
    return float(reg['views'][v]['dwell_s']*1e6*np.prod(reg['crop_yxhw'][-2:]))
def args():
    a=argparse.ArgumentParser()
    a.add_argument('input',type=Path,help="Folder containing extracted Drive parts, or a single SEM_Benchmark root.")
    a.add_argument('out',type=Path)
    a=a.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    return a.input,a.out

