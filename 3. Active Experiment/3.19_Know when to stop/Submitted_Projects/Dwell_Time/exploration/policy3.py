"""Three-action policy.
  1. Acquire bse_low. Measure at the fold-selected physical blur.
  2. ABSTAIN if the estimate moves by more than 2*TOL when blur goes 0.3 -> 0.65 um
     (label-free rule tied to the declared tolerance, fixed before evaluation).
  3. Else UPGRADE to bse_high (dark AND smooth) if dark-class spread >= tau (tau chosen on
     training specimens, cross-fitted), else ACCEPT the low-dwell measurement.
Controls share the same abstention rule so the effect of upgrading is isolated."""
import numpy as np, json
from policy import *
ABST = 2 * TOL / 100

def run(upgrade_rule, seed=None):
    rows=[]
    for s in SPECS:
        train=[r for r in ROIS if SPEC[r]!=s]; test=[r for r in ROIS if SPEC[r]==s]
        k_low,k_high=choose(train)
        f=dict(s=s,train=train,test=test,k_low=k_low,k_high=k_high)
        alive=[r for r in test if signals(r,k_low)['s_scale']<=ABST]
        up=set(upgrade_rule(dict(f,test=alive)))
        for r in test:
            ab = r not in alive
            est = DS[r]['bse_high'][k_high] if r in up else PH[r]['bse_low'][k_low]
            cost = COST[r]['bse_low'] + (COST[r]['bse_high'] if r in up else 0)
            rows.append(dict(roi=r,spec=s,action='abstain' if ab else ('upgrade' if r in up else 'accept'),
                             est=est,err=abs(est-REF[r])*100,cost=cost))
    acc=[x for x in rows if x['action']!='abstain']
    m=lambda xs,key: float(np.mean([np.mean([x[key] for x in xs if x['spec']==s]) for s in SPECS if any(x['spec']==s for x in xs)]))
    return dict(cond_mae=m(acc,'err'), mae_all=m(rows,'err'), cost=m(rows,'cost'), coverage=len(acc)/len(rows),
                wrong=sum(x['err']>TOL for x in acc), n_up=sum(x['action']=='upgrade' for x in rows), rows=rows)

def seq_spread(f):
    return sequential('s_spread')(f)

res={'accept all alive (low only)':run(lambda f:[]),
     'upgrade all alive':run(lambda f:f['test']),
     'three-action (spread gate)':run(seq_spread)}
for name,r in res.items():
    print(f"{name:30s} accepted MAE {r['cond_mae']:5.2f} pp | coverage {r['coverage']*100:3.0f}% | wrong stops {r['wrong']} | upgrades {r['n_up']} | cost {r['cost']/1e6:5.2f} M")
k=res['three-action (spread gate)']['n_up']
# random with the same number of upgrades among alive ROIs, distributed as the gate did per specimen
per={s:sum(1 for x in res['three-action (spread gate)']['rows'] if x['spec']==s and x['action']=='upgrade') for s in SPECS}
rnd=[]
for sd in range(20):
    def d(f,sd=sd):
        rng=np.random.default_rng(sd+1000*SPECS.index(f['s'])); n=min(per[f['s']],len(f['test']))
        return list(rng.choice(f['test'],n,replace=False)) if n else []
    rnd.append(run(d))
cm=[r['cond_mae'] for r in rnd]; wr=[r['wrong'] for r in rnd]
print(f"{'random, same upgrades (20 seeds)':30s} accepted MAE median {np.median(cm):5.2f} [{min(cm):.2f}-{max(cm):.2f}] | wrong stops median {np.median(wr)} | gate better than {np.mean([c>res['three-action (spread gate)']['cond_mae'] for c in cm])*100:.0f}% of seeds")
print()
for x in res['three-action (spread gate)']['rows']:
    print(f"  {x['roi']:30s} {x['action']:8s} est {100*x['est']:5.1f} ref {100*REF[x['roi']]:5.1f} err {x['err']:5.1f}")
json.dump({k:{kk:vv for kk,vv in v.items()} for k,v in res.items()},open('policy3_results.json','w'),indent=1,default=float)
