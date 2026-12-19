from evaluate import *
import twinlitho_workflows as v2
from pathlib import Path
out=Path('trade');out.mkdir(exist_ok=True)
def write(name,rows):
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
ck=torch.load('best.pt',weights_only=True,map_location='cpu')
net=UNet();net.load_state_dict(ck['state']);net.eval()
@torch.inference_mode()
def plan(t):return predict(net,t,ck['scale'])
def adj(d,g,c):return np.where(d>=c,np.minimum(d*g,4.),0.)
def run(ts,ps,options,tag):
    plans=[];times=[]
    plan(ts[0])
    for t in ts:
        start=perf_counter();plans.append(plan(t));times.append(1000*(perf_counter()-start))
    rows=[];details=[]
    for g,c in options:
        costs=[];scores=[];doses=[]
        for i,(t,d) in enumerate(zip(ts,plans)):
            start=perf_counter();a=adj(d,g,c);costs.append(times[i]+1000*(perf_counter()-start))
            doses.append(a.mean());vals=[]
            for j,model in enumerate(ps[i]):
                m=model.forward(a)>=1
                val=(m*t).sum()/np.logical_or(m,t).sum()
                vals.append(val)
                details.append(dict(layout=i,trial=j,gain=g,cutoff=c,dose=a.mean(),iou=val,empty=int(not m.any())))
            scores.append(vals)
        z=np.array(scores)
        rows.append(dict(gain=g,cutoff=c,dose=np.mean(doses),nominal=z[:,0].mean(),random=z[:,1:].mean(),median_ms=np.median(costs)))
    for a in rows:
        def vec(r):return np.array([-r['dose'],r['nominal'],r['random'],-r['median_ms']])
        a['pareto']=int(not any((vec(b)>=vec(a)).all() and (vec(b)>vec(a)).any() for b in rows))
    write(tag,rows);write(tag+'_cases',details)
    return rows
v=np.load('validation.npz')
ps=[[TwinLitho(Process(core=float(c),gain=float(g),dx=int(x),dy=int(y))) for c,g,x,y in row] for row in v['process']]
opts=[(g,c) for g in [1.,.98,.96,.93,.9,.85,.75,1.04] for c in [0.,.25,.5,.75,1.,1.25,1.5,2.]]
rows=run(v['target'].astype(float),ps,opts,'validation_curve')
base=rows[0]
best=min((r for r in rows if all(r[k]>=.98*base[k] for k in ['nominal','random'])),key=lambda r:r['dose'])
print(base,best,flush=True)
g,c=best['gain'],best['cutoff']
ids=[(f,i) for f in ['lines','dots','rings','bowtie'] for i in range(1100,1112)]
ts=[geometry(*k) for k in ids]
rng=np.random.default_rng(8741)
draws=[TwinLitho(Process(dx=2,dy=-1))]+[TwinLitho(Process(core=rng.uniform(.85,1.45),gain=rng.uniform(.82,1.18),dx=int(rng.integers(0,5)),dy=int(rng.integers(-3,2)))) for _ in range(16)]
write('processes',[vars(p.process) for p in draws])
write('layouts',[dict(layout=i,family=f,seed=s) for i,(f,s) in enumerate(ids)])
print(run(ts,[draws]*len(ts),[(1.,0.),(g,c)],'fresh'),flush=True)
virtual=[]
for mode in ['SEM','STEM']:
    for f in ['bowtie','lines','dots','rings']:
        s=v2.Settings.preset(mode=mode,family=f,seed=2026)
        t=v2.layout(f,2026);d=plan(t)
        for label,a in [('original',d),('selected',adj(d,g,c))]:
            res=v2.run('drive',s,target=t,dose=a);r=res['recipe']
            assert r['virtual_only']
            virtual.append(dict(mode=mode,family=f,method=label,planned=res['scores'][0][0],delivered=res['scores'][1][0],dose=a.mean(),actual=np.mean(r['delivered_dose']),rmse=r['rmse'],points=len(r['commands']),skipped=r['skipped'],clipped=r['clipped'],estimated_us=r['estimated_us']))
            if label=='selected':
                v2.save_json(out/(mode+'_'+f+'.json'),res)
                if f=='bowtie':v2.save_csv(out/(mode+'_bowtie.csv'),r)
write('virtual',virtual)
