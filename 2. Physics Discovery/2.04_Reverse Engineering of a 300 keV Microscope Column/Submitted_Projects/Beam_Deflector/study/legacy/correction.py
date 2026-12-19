"""Advance a 102-shot calibrated prediction along the least constrained source direction."""
from pathlib import Path
from common import BASE,read,data,save,verify,seal
import numpy as np,sys
sys.path.insert(0,str(BASE.parent/'scale24'))
import predict
def corrected(doc,rows):
    if doc['acquisitions']!=102 or len(rows)!=102:raise ValueError('Requires 102 measurements.')
    with np.load(BASE.parent/'entry24/training.npz',allow_pickle=False) as arch:
        def cases(prefix):
            return [{k:arch[f'{s}_{prefix}{k}'] for k in ('r','raw','error','current','unit','shot','grad','sd')} for s in range(973,979)]
        trained=cases(''),arch['y'],cases('true_')
    variants,details=predict.correct(doc,rows,trained)
    for key in ('fixed','current','kernel','blend'):
        result=variants[key]
        assert result['identifiability']==doc['identifiability']
        for e,m in doc['estimates'].items():
            for k,pair in m.items():
                assert result['estimates'][e][k][1]==pair[1]
                if e not in ('c1_lens','c2_lens','c3_lens','c2_aperture'):
                    assert result['estimates'][e][k]==pair
    return variants,details
