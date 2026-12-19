"""Post-submission, unpublished. Run with --pilot before full execution."""
import os,sys,csv,json
from pathlib import Path
from time import perf_counter
start=perf_counter()
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
from evaluate import UNet,torch,predict
from twinlitho import Process,metrics,geometry,replace
from physics import Physics,np,project
torch.set_num_threads(os.cpu_count())
out=here/'wp2'
out.mkdir(exist_ok=True)
pilot='--pilot' in sys.argv
status='post-submission, unpublished'
def write(name,items):
    with open(out/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
nom=Process(dx=2,dy=-1)
model=Physics(nom)
method=json.loads((here/'wp1/selection.json').read_text())['method']
exposure=float(method.split()[1][1:])
steps=int(method.split()[2][1:])
print(status,'robust draws seed 2028, joint seed 2027',method,flush=True)
rng=np.random.default_rng(2028)
train=[Physics(Process(core=rng.uniform(.85,1.45),gain=rng.uniform(.82,1.18),dx=int(rng.integers(0,5)),dy=int(rng.integers(-3,2)))) for _ in range(8)]
rate=.95/np.mean([m.process.gain**2 for m in train])
conds={'public':Physics(Process(core=1.35,gain=.87,dx=4,dy=0))}
for key,values in [('core',[1.6,1.8]),('gain',[.75,1.25]),('dx',[-2,6]),('dy',[-5,3])]:
    for val in values:conds[f'{key} {val}']=Physics(replace(nom,**{key:val}))
rng=np.random.default_rng(2027)
for i in range(16):
    c=rng.uniform(1.45,1.9)
    g=rng.uniform(*[(.70,.82),(1.18,1.30)][rng.integers(2)])
    x=int(rng.choice([-2,-1,5,6]));y=int(rng.choice([-5,-4,2,3]))
    conds[f'joint {i+1:02}']=Physics(Process(core=c,gain=g,dx=x,dy=y))
settings=[dict(status=status,name=k,**vars(m.process)) for k,m in list(conds.items())+[(f'training {i+1}',m) for i,m in enumerate(train)]]
if pilot:write('conditions.csv',settings)
else:
    assert [list(map(str,r.values())) for r in settings]==list(csv.reader(open(out/'conditions.csv')))[1:]
def robust(t,b):
    d=np.clip(1.6*t,0,4)
    for _ in range(steps):
        grad=sum(m.adjoint(m.forward(d)-exposure*t) for m in train)/len(train)
        d=project(d-rate*grad,b)
    return d
if pilot:
    v=np.load(root/'validation.npz')
    ids=['lines_500','dots_500','rings_500']
    ck=torch.load(root/'best.pt',map_location='cpu',weights_only=True)
    net=UNet();net.load_state_dict(ck['state']);net.eval()
    cache={}
    with torch.inference_mode():
        for k in ids:
            t=v['target'][list(v['ids']).index(k)].astype(float)
            a=predict(net,t,ck['scale'])
            d=np.where(a>=.25,np.minimum(4,a*1.04),0.)
            cache['net_'+k]=d
            cache['physics_'+k]=model.inverse(t)[0]
            cache['matched_'+k]=model.inverse(t,steps=steps,penalty=0,exposure=exposure,budget=d.mean())[0]
else:
    ids=[f'{f}_{s}' for f in ('lines','dots','rings','bowtie') for s in range(1100,1112)]+[f'{f}_{s}' for f in ('lines','dots','rings') for s in range(100,104)]
    z=np.load(here/'wp1/nominal.npz')
    cache={m+'_'+k:z[m+'_'+k] for m in ['net','physics','matched'] for k in ids}
def job(k):
    f,i=k.split('_')
    t=geometry(f,int(i))
    split='validation' if pilot else 'fresh' if int(i)>=1100 else 'held-out'
    d=cache['net_'+k]
    plans={'Selected U-Net':d,'Physics 35':cache['physics_'+k],'Matched physics':cache['matched_'+k],'Robust physics':robust(t,d.mean())}
    rows=[]
    for name,a in plans.items():
        assert a.min()>=0 and a.max()<=4 and np.isfinite(a).all()
        if name!='Physics 35':assert abs(a.mean()-d.mean())<1e-6
        for label,sim in conds.items():
            mask=sim.forward(a)>=1
            rows.append(dict(status=status,split=split,layout=k,method=name,condition=label,range='in' if label=='public' else 'out',mean_dose=a.mean(),empty=int(not mask.any()),**metrics(mask,t,.5)))
    return rows
ready=perf_counter()
rows=[]
with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
    for i,part in enumerate(pool.map(job,ids)):
        rows.extend(part)
        if (i+1)%12==0:print(i+1,perf_counter()-start,flush=True)
assert len(rows)==len(ids)*100
write('pilot.csv' if pilot else 'scores.csv',rows)
end=perf_counter()
print('startup and loading',ready-start,'experiment',end-ready,'total',end-start,'estimate',ready-start+(end-ready)*60/len(ids))
