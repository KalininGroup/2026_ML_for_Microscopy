"""Generate each angle midpoint from the *parameters* of adjacent kit nodes."""
import argparse,queue,sys,json
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import cascade_hunters as ch
from cascade_hunters.params import write_params
import run_grid as grid
from run_grid import compute

DEV={(5,8),(6,8),(7,8),(8,8)}

def design():
    nodes=[(round(r['theta']*100),round(r['eps']),round(r['w0w1']*10)) for r in ch.theory_index()]
    assert len(set(nodes))==len(nodes)==86
    mid=sorted((t+1,e,r) for t,e,r in nodes if (t+2,e,r) in nodes)
    assert len(mid)==71 and all(t in (101,103,105,107,109) for t,e,r in mid)
    assert len(set((e,r) for t,e,r in mid))==15
    parts={name:[p for p in mid if (p[1:] in DEV)==dev] for name,dev in [('dev',True),('confirm',False)]}
    assert [len(parts[k]) for k in ('dev','confirm')]==[20,51]
    assert sum((t+2,e,r) in parts['confirm'] for t,e,r in parts['confirm'])==40
    return parts

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--solver',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=['dev','confirm'],required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    parser.add_argument('--subset',default='0/1')
    parser.add_argument('--threads',type=int,default=1)
    a=parser.parse_args()
    i,n=map(int,a.subset.split('/'))
    assert 0<=i<n
    base=design()[a.stage]
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/(a.stage+'_plan.json')).write_text(json.dumps(base)+'\n')
    grid.write_params=write_params
    items=queue.Queue()
    for p in base[i::n]:items.put(p)
    typ='cpu' if a.devices=='cpu' else 'cuda'
    devices=[None] if typ=='cpu' else list(map(int,a.devices.split(',')))
    assert len(devices)==len(set(devices))
    failed=[]
    def worker(dev):
        while True:
            try:pt=items.get_nowait()
            except queue.Empty:return
            try:compute(a,typ,pt,dev)
            except Exception as exc:
                failed.append((pt,str(exc)));print('error',pt,exc,flush=True)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures=[pool.submit(worker,d) for d in devices]
        for f in futures:f.result()
    if failed:raise RuntimeError(failed)
if __name__=='__main__':main()
