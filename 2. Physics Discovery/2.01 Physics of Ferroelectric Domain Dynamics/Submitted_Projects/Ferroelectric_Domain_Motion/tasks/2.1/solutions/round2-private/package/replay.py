"""One arm on one panel. No model sees target metadata, movie ID or suffix."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from movie import N, SHAPE, frames, mask, timing, threshold
from guard import forecast
from metrics import measures, summarize
from score import evaluate

ranges = {"dev":{"CC":(3,46),"DD":(3,46)},
          "confirm":{"CC":(58,81),"DD":(58,80),"HH":(15,39)},
          "review":{"CC":(49,55),"DD":(49,55),"HH":(3,12)}}

def independent(a,b):
    # Find high-side transitions by adjacent differences and query actual coordinates.
    from scipy.spatial import cKDTree
    def coords(x):
        y=np.zeros_like(x)
        for axis in (0,1):
            u,v=x.swapaxes(0,axis),y.swapaxes(0,axis)
            v[:-1] |= u[:-1] & ~u[1:]
            v[1:] |= u[1:] & ~u[:-1]
        return np.argwhere(y)
    x,y=coords(a),coords(b)
    if not len(x) or not len(y):
        return float(np.hypot(*a.shape)) if len(x)+len(y) else 0.
    return (cKDTree(x).query(y)[0].mean()+cKDTree(y).query(x)[0].mean())/2

def run(root, out, tag, method, panel, hc=None):
    before = time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    start,stop = ranges[panel][tag]
    rows = timing(root, tag, stop)
    images = iter(frames(root,tag,stop))
    data = np.empty((stop,*SHAPE),np.float32)
    for k in range(start):
        data[k],_ = next(images)
    cases = []
    pred = bytearray()
    truth = bytearray()
    for k in range(start,stop):
        tic = time.monotonic()
        t,p = forecast(data[:k].copy(), method)
        elapsed = time.monotonic()-tic
        if t!=threshold(data[:k]):
            raise ValueError("threshold changed")
        last = mask(data[k-1], t)
        pred.extend(np.packbits(p).tobytes())
        data[k], delay = next(images)
        q = mask(data[k], t)
        truth.extend(np.packbits(q).tobytes())
        dt = float(rows[k]["t_meas_s"])-float(rows[k-1]["t_meas_s"])
        if dt<=0:
            raise ValueError("nonpositive interval")
        record=measures(last,p,q)
        if abs(independent(p,q)-record["wall_px"])>1e-10:
            raise ValueError("wall mismatch")
        motion=int((mask(data[k-2],t)!=last).sum())
        if method in ("quiet","guard") and motion<=.03*last.size and np.any(p!=last):
            raise ValueError("fallback violated")
        cases.append(dict(tag=tag,k=k,method=method,threshold=t,dt_s=dt,gif_ms=delay,
                          nominal_s=float(rows[k]["ImageFrameTime"]),bias_V=float(rows[k]["TipVoltage"]),
                          predict_s=elapsed,prior_motion=motion,**record))
    with (out/"cases.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=cases[0])
        writer.writeheader()
        writer.writerows(cases)
    (out/"masks.bin").write_bytes(pred)
    counts=evaluate(pred,truth,start,stop)
    if list(counts["instances"].values()) != [r["errors"] for r in cases]:
        raise ValueError("independent score differs")
    if hc:
        from verify import verify
        verify(hc,out,start,stop,method,pred,truth)
    summary = dict(tag=tag,method=method,start=start,stop=stop,
                   sha256=hashlib.sha256(pred).hexdigest(),
                   target_hash=hashlib.sha256(truth).hexdigest(),
                   seconds=time.monotonic()-before,prediction_s=sum(x["predict_s"] for x in cases),
                   **summarize(cases))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("movie",choices=N)
    parser.add_argument("method")
    parser.add_argument("panel",choices=ranges)
    parser.add_argument("--hc",type=Path)
    a=parser.parse_args()
    run(a.data,a.output.resolve(),a.movie,a.method,a.panel,a.hc.resolve() if a.hc else None)

