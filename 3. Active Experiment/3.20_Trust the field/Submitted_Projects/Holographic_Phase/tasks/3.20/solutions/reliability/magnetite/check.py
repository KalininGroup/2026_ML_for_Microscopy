"""Historical magnetite minus stack. Disjoint halves, no absolute truth."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import fft
import baseline, flow, nearest, dm4
from instances import joint, phase_delta

CROPS = {1:'d31a4cace641b3311b420872ca234c6bf29a7bf0492f5ffba1f64e6e9d733067',
         16:'df32a9fe4e35abeeeb076736600464ac669c7072c52f0271997df9914f3ccbab'}
RAW = {'obj':'89f42bbf08070938f8128947e02c1fc894533cdde8eb40cdafa4e07ed6cdd6bf',
       'ref':'d7a54b5d6707b00d86c24b15a8f2454b23d2671ab360397dc1c9eed23bdb3973'}
SPLITS = {'blocked':list(range(7)), 'balanced':[0,3,4,7,8,11,12],
          'alternating':list(range(0,14,2)), 'alternate':[0,1,4,5,8,9,12]}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(2**20), b''):
            digest.update(buf)
    if digest.hexdigest()!=expected:
        raise ValueError(f'Unexpected file {path}')


def read(offset, cache, raw):
    if cache:
        path = cache/f'offset{offset}.npz'
        verify(path,CROPS[offset])
        with np.load(path,allow_pickle=False) as data:
            return {k:data[k] for k in RAW}
    d = {}
    for key in RAW:
        path = raw/f'stack_{key}_minus.dm4'
        verify(path, RAW[key])
        data = dm4.image(path)[0]
        assert data.shape==(30,3838,3710)
        d[key] = np.stack([fft.rfft2(a.astype('float32'),workers=1)[103:296,45:238].copy()
                           for a in data[offset:offset+14]])
    return d


def burst(data, idx, arm):
    t = np.array(idx)-6.5
    one_side = t.min()>0 or t.max()<0
    method = {'piston':baseline,'linear':flow,'guarded':nearest if one_side else baseline}[arm]
    shifts = method.motion(data['obj'][idx], t)
    return joint(data,idx,shifts), shifts.tolist()


def rms(a):
    return float(np.sqrt(np.mean(a*a)))


def compare(data, offset, arm):
    result = {}
    for name,i in SPLITS.items():
        j = sorted(set(range(14))-set(i))
        a, sa = burst(data,i,arm)
        b, sb = burst(data,j,arm)
        error = phase_delta(a,b)
        delta = np.stack((error[1:,:-1]-error[:-1,:-1],error[:-1,1:]-error[:-1,:-1]))
        gradient = np.angle(np.exp(1j*delta))
        result[name] = dict(phase=rms(error),gradient=rms(gradient),
                            object_frames=14,reference_frames=14,
                            A=[k+offset for k in i],B=[k+offset for k in j],
                            shifts_A=sa,shifts_B=sb)
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('arm', choices=['piston','linear','guarded'])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--cache',type=Path)
    g.add_argument('--raw',type=Path)
    args = p.parse_args()
    idx = int(args.folder.name)
    result = compare(read(idx,args.cache,args.raw),idx,args.arm)
    args.folder.mkdir(parents=True,exist_ok=True)
    (args.folder/(args.arm+'.json')).write_text(json.dumps(result,allow_nan=False,indent=1))
    print({k:(r['phase'],r['gradient']) for k,r in result.items()})
