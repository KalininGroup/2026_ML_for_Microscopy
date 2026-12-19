"""Three validation layouts only. Post-submission, unpublished."""
from time import perf_counter
start=perf_counter()
import os,sys,csv,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from evaluate import UNet,torch,predict
from twinlitho import Process,metrics
from physics import Physics,np
torch.set_num_threads(os.cpu_count())
out=Path(__file__).parent
sim=Physics(Process(dx=2,dy=-1))
ck=torch.load(root/'best.pt',map_location='cpu',weights_only=True)
net=UNet()
net.load_state_dict(ck['state'])
net.eval()
v=np.load(root/'validation.npz')
ids=['lines_500','dots_500','rings_500']
targets={k:v['target'][list(v['ids']).index(k)].astype(float) for k in ids}
def score(k,d,method,**params):
    m=sim.forward(d)>=1
    assert np.isfinite(d).all() and d.min()>=0 and d.max()<=4
    return dict(status='post-submission, unpublished',layout=k,method=method,
        mean_dose=d.mean(),empty=int(not m.any()),**metrics(m,targets[k],.5),**params)
def physics(job):
    k,e,p,b=job
    plans={}
    sim.inverse(targets[k],steps=200,exposure=e,penalty=p,budget=b,snapshots=plans)
    if b is not None:
        assert max(abs(d.mean()-b) for d in plans.values())<1e-6
    return [score(k,d,'matched' if b is not None else 'sweep',steps=i,exposure=e,penalty=p,budget=b) for i,d in plans.items()]
ready=perf_counter()
with torch.inference_mode():
    raw={k:predict(net,t,ck['scale']) for k,t in targets.items()}
budget={k:np.where(d>=.25,np.minimum(4,d*1.04),0.).mean() for k,d in raw.items()}
inferred=perf_counter()
grid=[1.4,1.7,2.,2.5,3.]
with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
    rows=list(pool.map(physics,[(k,e,p,None) for e in grid for p in [.008,0] for k in ids]))
    swept=perf_counter()
    rows+=list(pool.map(physics,[(k,e,0,budget[k]) for e in grid for k in ids]))
    matched=perf_counter()
    def adjust(job):
        k,g,c=job
        d=raw[k]
        return score(k,np.where(d>=c,np.minimum(d*g,4.),0.),'U-Net',gain=g,cutoff=c)
    flat=[r for group in rows for r in group]
    flat+=list(pool.map(adjust,[(k,g,c) for g in [1.,.98,.96,.93,.9,.85,.75,1.04] for c in [0.,.25,.5,.75,1.,1.25,1.5,2.] for k in ids]))
assert len(flat)==282
with open(out/'pilot.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for r in flat for key in r)))
    w.writeheader();w.writerows(flat)
end=perf_counter()
stats=dict(status='post-submission, unpublished',ids=ids,threads=torch.get_num_threads(),startup=ready-start,inference=inferred-ready,sweep=swept-inferred,matched=matched-swept,variants_and_csv=end-matched,seconds=end-ready,total=end-start,projected_seconds=ready-start+(end-ready)*104/3)
print(stats)
(out/'pilot.json').write_text(json.dumps(stats,indent=2))
