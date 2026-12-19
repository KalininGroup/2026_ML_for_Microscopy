"""Family index, held-out rows and run labels for the family exclusion study."""
from pathlib import Path
import numpy as np
import sys,json,time,hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'robust'))
from worlds import Library,ACTUAL,TRAIN_N,save,digest,RENDERERS,STRESS
SEEDS=(730801,730802,730803,730804)
FRESH=964365


def fold_masks(labels):
    families,groups=np.unique(labels[:,1:],return_inverse=True,axis=0)
    groups=groups.reshape(-1)
    assert len(labels)==86 and len(families)==15
    for fold in range(15):
        assert np.unique(labels[groups!=fold,0]).size==6
    return families,groups


def stem(path,fold,fov,arm,seed):
    return path/('fold%02d'%fold)/('fov%d_%s_%d'%(fov,arm,seed))
