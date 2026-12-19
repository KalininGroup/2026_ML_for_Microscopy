"""Generate normalized display images directly from the noiseless controls."""
import sys,json,argparse
from pathlib import Path
import numpy as np
from noiseless import observations,truth,Library,axes,array_hash

def main():
    parser=argparse.ArgumentParser()
    for k in ('offgrid','results','out'):parser.add_argument('--'+k,type=Path,required=True)
    a=parser.parse_args()
    lib=Library();u,v=axes('wide');maps=[];labels=[]
    a.out.mkdir(exist_ok=True,parents=True)
    for mode in ('native','common'):
        group,keys,_=truth('null',lib,a.offgrid,mode)
        for obj,key in zip(group,keys):
            y,volts,gates=observations(obj)
            sig=y[np.searchsorted(volts,u)][:,np.searchsorted(gates,v)]
            maps.append(sig);labels.append(mode+'_'+key)
            normalized=sig/sig.mean(axis=0,keepdims=True)
            np.savez_compressed(a.out/('crop_'+labels[-1]+'.npz'),normalised=normalized,bias=u,gate=v)
    calc=json.loads((a.results/'crops.json').read_text())
    assert array_hash(np.stack(maps))==calc['sha256']
    assert set(labels)==set(calc['samples'])
    print('Verified',len(labels),'maps',calc['sha256'])
if __name__=='__main__':main()
