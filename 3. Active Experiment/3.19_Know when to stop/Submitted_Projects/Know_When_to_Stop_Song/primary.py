"""Minimal single-view demonstration, separate from all reference scoring and controls."""
from replay import C,B,T,Dataset,Replay,ev,json,np
import csv,sys

def measure(replay, fitted):
    low=replay.request(B)
    s,_=ev.predict(low.image,[fitted],C)
    action=ev.decide(s,T,'directional',False)
    return dict(prediction_fraction=s['value']/100,stress_pp=s['directional'],
                gain_pp=s['gain'],loss_pp=s['loss'],action=action,
                reported_fraction=s['value']/100 if action=='Accept' else None,
                requested=';'.join(replay.requested),cost_proxy=float(replay.cost))

def demo():
    ds=Dataset('data/processed')
    assert not ds.synthetic
    for h,tr,te in ds.folds():
        assert all(r['specimen']!=h for r in tr)
        m=ev.train([ev.sample(r['roi'],ds.image(r['roi'],B),ds.label(r['roi']),C) for r in tr],C)
        for r in te:
            def loader(k,v):
                assert k==r['roi'] and v==B
                return ds.image(k,v)
            yield dict(held_out_specimen=h,roi=r['roi'],**measure(Replay(r,loader),m))
if __name__=='__main__':
    rows=list(demo())
    out=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
