"""Frozen evaluator. The candidate receives measured arrays and past state only."""
from pathlib import Path
import json, sys, time, hashlib
import numpy as np
from inventory import reader, sha, pixels, HERE
from interface import predict, next_rows

def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()

def run(root, split, method, out):
    if not __debug__: raise RuntimeError('checks require normal Python mode')
    kit = reader(root)
    cases = json.loads((HERE/'manifest.json').read_text())['cases']
    assert len(set(r['pixels'] for r in cases)) == len(cases)
    assert split in ('dev','confirm','review')
    out.mkdir()
    records = []
    state = last = None
    with (out/'primary.bin').open('xb') as stream:
        for record in cases:
            if record['split'] != split: continue
            file = root/'data12/Images'/record['name']
            assert sha(file) == record['sha']
            x = kit._channels_last(kit.load(file))
            assert pixels(x) == record['pixels']
            h,w = x.shape[:2]
            cold = last != record['sequence']
            if cold:
                state = None
                t = time.perf_counter_ns()
                keep = next_rows(h,method)
                initial_ms = (time.perf_counter_ns()-t)/1e6
            else:
                keep = following
                initial_ms = 0.
            last = record['sequence']
            assert keep.shape == (h,) and keep.dtype == bool and 4*keep.sum()==3*h
            start = time.perf_counter_ns()
            result = predict(x[keep].copy(),keep.copy(),state,method)
            state = result['observed'],result['keep']
            mid = time.perf_counter_ns()
            following = next_rows(h,method,state)
            end = time.perf_counter_ns()
            pred,std = result['pred'],result['std']
            assert np.array_equal(pred[keep],x[keep]) and not std[keep].any()
            assert np.isfinite(pred).all() and np.isfinite(std).all() and (std>=0).all()
            assert following.dtype == bool and following.shape==(h,) and following.sum()==keep.sum()
            assert following[0] and following[-1] and np.all(following[:-1]|following[1:])
            mask = np.broadcast_to(~keep[:,None],(h,w))
            scores = kit.compute_metrics(x,pred,mask,std)
            err = abs(x[~keep]-pred[~keep])
            half = result['halfwidth90'][~keep]
            assert half.max() <= float(np.ptp(x[keep].astype(float))) * (1+1e-12)
            if err.ndim == 3:
                err,half = err.mean(-1),1.645*std[~keep].mean(-1)
            assert np.isclose(scores['coverage_90'],np.mean(err<=half))
            span = float(np.ptp(x.astype(float))) or 1.
            scores = {k:float(v) if np.isfinite(v) else None for k,v in scores.items() if not k.startswith('full_')}
            row_loss = ((x[~keep]-pred[~keep])**2).reshape(len(err),-1).mean(1)
            scores.update(worst_row=int(np.flatnonzero(~keep)[row_loss.argmax()]),
                          row_share=float(row_loss.max()/(row_loss.sum() or 1.)),
                          skipped=np.flatnonzero(~keep).tolist(), nmse=scores['MSE']/span**2, interval=float(np.mean(2*half+20*np.maximum(err-half,0))/span),
                          max_half=float(half.max()/span), mean_half=float(half.mean()/span),
                          mask=digest(keep), next_mask=digest(following), pred=digest(pred), std=digest(std),
                          measured=int(keep.sum()), changed=0, cold=cold, plan_ms=max(initial_ms,(end-mid)/1e6),
                          cycle_ms=initial_ms+(end-start)/1e6)
            stream.write(keep.tobytes())
            stream.write(pred[~keep].astype('<f8').tobytes())
            np.savez(out/f"{len(records):03}.npz",**result,keep_next=following)
            records.append({**record,**scores})
    assert records
    report=dict(method=method,split=split,cases=records,primary=sha(out/'primary.bin'),
                hashes={p.name:sha(p) for p in HERE.glob('*.py')})
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(method,split,len(records),report['primary'])

if __name__ == '__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],Path(sys.argv[4]))
