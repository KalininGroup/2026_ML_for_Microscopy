"""Blind inference. Read only the three input maps and theory."""
from pathlib import Path
import numpy as np,sys,json,time,resource,csv
from cascade_hunters.io import theory_index,data_dir

def main(mode,root,dest):
    if mode in ('starter','profile'):
        from controls import Controls
        model=Controls(mode)
    else:
        from matcher import Matcher
        model=Matcher('full' if mode=='sharp' else mode)
        if mode=='sharp':
            # Identical comparison budget, no extra energy broadening or c-orbital mixing.
            model.bank[1:]=model.bank[0]
            model.widths=[0.]*len(model.widths)
            model.mix=[0.]*len(model.mix)
    bank={r['name']:r for r in theory_index()}
    assert len(bank)==86
    out={}
    t=time.monotonic()
    for i,p in enumerate(sorted(root.iterdir())):
        if not p.is_dir(): continue
        x,g,b=[np.load(p/(key+'.npy'),allow_pickle=False).astype(float) for key in ('didv','gate','bias')]
        assert x.shape==(len(b),len(g)) and all(np.isfinite(a).all() for a in [x,g,b])
        k,diag=model.predict(x,g,b)
        assert k in bank
        out[p.name]=dict(choice=k,**diag)
        if len(out)%10==0:print(len(out),round(time.monotonic()-t,2),flush=True)
    dest.write_text(json.dumps(out,allow_nan=False))
    with dest.with_suffix('.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['id','theta','eps','w0w1'],extrasaction='ignore')
        writer.writeheader()
        for i,r in out.items(): writer.writerow(dict(id=i,**bank[r['choice']]))
    print('peak_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
