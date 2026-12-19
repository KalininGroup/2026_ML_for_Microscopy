"""On-PC acceptance test. GUI rendering is exercised with a withdrawn Tk window."""
import argparse
import csv
from datetime import datetime
import threading
import time
from pathlib import Path
import numpy as np
import cv2 as cv
from motion import ROOT
from .demo import frames
from .__main__ import gui,options


def records(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def bench(hz,count,incremental,output):
    if not (.1<=hz<=50 and 5<=count<=5000):
        raise ValueError('Choose 0.1–50 Hz and 5–5000 frames.')
    folder=output/datetime.now().strftime('rate_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    inputs=folder/'images'
    inputs.mkdir()
    args=[str(inputs),'--output',str(folder)]
    if incremental:
        args.append('--incremental')
    opts=options(args)
    opts.timeout_ms=int(1000*(60+count*(1/hz+1)))
    source=[cv.imencode('.tif',a)[1].tobytes() for _,a in frames()]
    def send(i):
        p=inputs/f'frame{i:05}.part'
        p.write_bytes(source[0 if i==0 else 1+(i-1)%7])
        p.rename(p.with_suffix('.tif'))
    send(0)
    started=threading.Event()
    cancel=threading.Event()
    stamps={}
    def write():
        if not started.wait(30):
            return
        start=time.perf_counter()
        for i in range(1,count+1):
            if cancel.wait(max(0,start+(i-1)/hz-time.perf_counter())):
                return
            send(i)
            stamps[f'frame{i:05}.tif']=time.time_ns()
    run=[]
    def on_display(info,stop):
        if not run:
            run.append(info['folder'])
        if info['state']=='REFERENCE':
            started.set()
        if info.get('file')==f'frame{count:05}.tif':
            stop.set()
    writer=threading.Thread(target=write,daemon=True)
    writer.start()
    try:
        gui(opts,on_display)
    finally:
        cancel.set()
        writer.join(2)
    import gc
    gc.collect()
    root=run[0]
    delivered={r['file']:int(r['sent_ns']) for r in records(root/'delivery.csv')}
    data=records(root/'timeline.csv')[1:]
    if len(stamps)!=count:
        raise RuntimeError('Test interrupted before the requested frame count')
    latencies=[(delivered[name]-t)/1e6 for name,t in stamps.items() if name in delivered]
    def p(v,k):
        return round(float(np.percentile(v,k)),2)
    analysis=[float(r['analysis_ms']) for r in data if r['analysis_ms']]
    result=dict(mode='incremental' if incremental else 'direct',hz=hz,sent=count,
                archived=sum(bool(r['archive']) for r in data),displayed=len(latencies),
                max_queue=max(int(r['backlog']) for r in data),analysis_median_ms=p(analysis,50),
                analysis_p95_ms=p(analysis,95),widget_median_ms=p(latencies,50),widget_p95_ms=p(latencies,95),
                last_widget_ms=round(latencies[-1],2),run=root.name)
    with (folder/'result.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=result)
        w.writeheader()
        w.writerow(result)
    print(result,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hz',type=float,default=3)
    p.add_argument('--count',type=int,default=30)
    p.add_argument('--incremental',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'review'/'rates')
    o=p.parse_args()
    bench(o.hz,o.count,o.incremental,o.output)
