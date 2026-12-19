"""Post-submission, unpublished. The pilot rows for seed 500 are reused."""
from time import perf_counter
start=perf_counter()
import os,sys,csv,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
from evaluate import UNet,torch,predict
from twinlitho import Process,metrics,geometry
from physics import Physics,np
torch.set_num_threads(os.cpu_count())
out=here/'wp1'
out.mkdir(exist_ok=True)
status='post-submission, unpublished'
sim=Physics(Process(dx=2,dy=-1))
ck=torch.load(root/'best.pt',map_location='cpu',weights_only=True)
net=UNet()
net.load_state_dict(ck['state'])
net.eval()
v=np.load(root/'validation.npz')
targets=dict(zip(v['ids'],v['target'].astype(float)))
archived=np.load(root/'plans.npz')
grid=[1.4,1.7,2.,2.5,3.]
selected='Selected U-Net'
def label(e,n,p,b):
    return f'Matched E{e} N{n}' if b else f'Sweep E{e} N{n} P{p:g}'
def uname(g,c):
    return selected if (g,c)==(1.04,.25) else f'Net G{g:g} C{c:g}'
def score(k,d,method):
    m=sim.forward(d)>=1
    assert np.isfinite(d).all() and d.min()>=0 and d.max()<=4
    return dict(status=status,split=split,layout=k,method=method,
        mean_dose=d.mean(),empty=int(not m.any()),**metrics(m,targets[k],.5))
def physics(job):
    k,e,p,b=job
    plans={}
    sim.inverse(targets[k],steps=200,exposure=e,penalty=p,budget=b,snapshots=plans)
    if b is not None:
        assert max(abs(d.mean()-b) for d in plans.values())<1e-6
    ans=[]
    for i,d in plans.items():
        name=label(e,i,p,b is not None)
        if split!='validation' and name in (winner,'Sweep E1.4 N35 P0.008'):
            cache[('matched_' if b is not None else 'physics_')+k]=d
        ans.append(score(k,d,name))
    return ans
def adjust(job):
    k,g,c=job
    d=raw[k]
    return score(k,chosen[k] if (g,c)==(1.04,.25) else np.where(d>=c,np.minimum(d*g,4.),0.),uname(g,c))
def write(name,items):
    with open(out/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
rows=[]
for r in csv.DictReader(open(here/'pilot.csv')):
    name=uname(float(r['gain']),float(r['cutoff'])) if r['method']=='U-Net' else label(float(r['exposure']),int(r['steps']),float(r['penalty']),r['method']=='matched')
    rows.append(dict(status=status,split='validation',layout=r['layout'],method=name,**{k:float(r[k]) for k in ['mean_dose','empty','IoU','Dice','edge_nm']}))
skip={r['layout'] for r in rows}
assert skip=={'lines_500','dots_500','rings_500'}
summary=[]
cache={}
families=['lines','dots','rings','bowtie']
for split,ids in [('validation',[k for k in targets if k not in skip]),('held-out',[f'{f}_{s}' for f in families[:3] for s in range(100,104)]),('bowties',[f'bowtie_{s}' for s in range(200,208)]),('fresh',[f'{f}_{s}' for f in families for s in range(1100,1112)])]:
    if split!='validation':
        for k in ids:
            f,s=k.split('_')
            targets[k]=geometry(f,int(s))
    with torch.inference_mode():
        raw={k:predict(net,targets[k],ck['scale']) for k in ids}
    chosen={k:np.where(d>=.25,np.minimum(d*1.04,4.),0.) for k,d in raw.items()}
    for k in ids:
        if split in ['held-out','bowties']:
            assert np.allclose(chosen[k],archived[k],atol=2e-6)
            chosen[k]=archived[k]
        if split!='validation':cache['net_'+k]=chosen[k]
    jobs=[(k,e,p,None) for e in grid for p in [.008,0] for k in ids]
    jobs.extend((k,e,0,chosen[k].mean()) for e in grid for k in ids)
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        for i,batch in enumerate(pool.map(physics,jobs)):
            rows.extend(batch)
            if (i+1)%120==0:print(split,i+1,len(jobs),round(perf_counter()-start,1),flush=True)
        rows.extend(pool.map(adjust,[(k,g,c) for g in [1.,.98,.96,.93,.9,.85,.75,1.04] for c in [0.,.25,.5,.75,1.,1.25,1.5,2.] for k in ids]))
    part=[r for r in rows if r['split']==split]
    assert len({(r['layout'],r['method']) for r in part})==len(part)==94*(36 if split=='validation' else len(ids))
    for name in sorted({r['method'] for r in part}):
        a=[r for r in part if r['method']==name]
        means={key:np.nanmean([r[key] for r in a]) if any(np.isfinite(r[key]) for r in a) else np.nan for key in ['mean_dose','IoU','Dice','edge_nm']}
        summary.append(dict(status=status,split=split,method=name,N=len(a),empty=int(sum(r['empty'] for r in a)),**means))
    if split=='validation':
        best=max((r for r in summary if r['method'].startswith('Matched')),key=lambda r:(r['IoU'],-int(r['method'].split('N')[1]),-float(r['method'].split('E')[1].split()[0])))
        winner=best['method']
        (out/'selection.json').write_text(json.dumps(best,indent=2))
    write('scores.csv',rows);write('summary.csv',summary)
    print(split,winner,len(rows),perf_counter()-start,flush=True)
assert len(cache)==204
np.savez_compressed(out/'nominal.npz',**cache)
