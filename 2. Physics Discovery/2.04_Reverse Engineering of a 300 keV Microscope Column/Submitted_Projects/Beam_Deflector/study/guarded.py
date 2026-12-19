"""ASTRA private L3 candidate. Pure postprocessing on one complete record."""
from pathlib import Path
import hashlib
import math
import json
import sys
import importlib.util

ROOT=Path(__file__).resolve().parent
FILES={'model.json': 'a65b19b007cd3fe78bf2f66895543eee9dcb88158ac2d26711b7550e377e1f02', 'candidate.py': '2b164cd594a85ef57aa82cf711687fbf6470e71feeeda100c332b47dd0dac8b2'}

def checked_bytes(name):
    data=(ROOT/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=FILES[name]:
        raise ValueError('changed calibration component '+name)
    return data

def load_model():
    checked_bytes('candidate.py')
    spec=importlib.util.spec_from_file_location('astra_l3_gun',ROOT/'candidate.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module,json.loads(checked_bytes('model.json'))

def promoted(doc,rows,design):
    """Only the three gun entries may be replaced. Never issue an acquisition."""
    if len(rows)!=102 or [row['control'] for row in rows]!=design:
        raise ValueError('unexpected calibration sequence')
    for row in rows:
        m=row['meta']
        if (m['binning']!=4 or not math.isclose(m['pixel_size_m'],56e-6,rel_tol=1.e-9)
                or m['exposure_s']!=.00013):
            raise ValueError('unsupported detector or exposure')
        if not all(math.isfinite(m[key]) and m[key]>0 for key in ['beam_current_A','electrons']):
            raise ValueError('invalid current or charge')
    C,model=load_model()
    d=C.readout(rows,doc)
    d['coeff']=C.response_grid(d)
    point,local,info=C.forecast(d,model['coefficients'],'learned')
    sd=C.width(local,model,'learned')
    out={key:[float(x),float(w)] for key,x,w in zip(C.NAMES,C.G.GUN+C.G.GSD*point,C.G.GSD*sd)}
    if set(out)!=set(doc['estimates'][C.GUN]) or len(out)!=3:
        raise ValueError('unexpected property schema')
    if not all(math.isfinite(x) and math.isfinite(w) and w>0 for x,w in out.values()):
        raise ArithmeticError('invalid calibrated estimate or width')
    print('L3 calibrated deflector',info,file=sys.stderr)
    return {**doc['estimates'],C.GUN:out}
