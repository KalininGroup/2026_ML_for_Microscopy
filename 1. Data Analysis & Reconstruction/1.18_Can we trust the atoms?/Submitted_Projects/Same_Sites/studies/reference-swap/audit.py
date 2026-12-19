"""Paired reference audit. Run against the saved displacement study in this repository."""
import numpy as np
from pathlib import Path
import sys,os,csv,json,hashlib
from scipy.spatial import cKDTree
base=Path(__file__).parent.resolve()
repo=Path(os.environ.get('PM_ARCHIVE',base.parent)).resolve()
u=repo/'uncertainty'
src=u/'transfer'
sys.path.insert(0,str(u))
from registration import peaks,TEST
from features import displacement,norm,local
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def get(f):return json.loads(f.read_bytes())
def csvrows(f):
    with f.open(encoding='utf-8-sig',newline='')as in_:
        return list(csv.DictReader(in_))
def table(f,rows):
    with f.open('x',encoding='utf8',newline='')as h:
        w=csv.DictWriter(h,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)

def register_units(z,field,ref):
    # Refit the entire individual image without seeding positions from the supplied references.
    px=peaks(field)
    xy=px[:,:2]+ref['shifts'][z]
    fixed=ref['pa'][:,:2]
    d,idx=cKDTree(xy).query(fixed)
    back=cKDTree(fixed).query(xy)[1]
    sel=(d<=2.)&(back[idx]==np.arange(len(idx)))
    cells=ref['ia']
    mask=sel[cells].all(1)
    return displacement(xy[idx[cells]])*15.625,mask

def collect(stack):
    ref=dict(np.load(src/'reference.npz',allow_pickle=False))
    va=displacement(ref['pa'][ref['ia'],:2])*15.625
    vb=displacement(ref['pb'][ref['ib'],:2])*15.625
    seal=get(src/'sealed.json')
    assert hashlib.sha256(stack.tobytes()).hexdigest()==seal['stack_hash']
    records=[]
    lookup={(r['image'],int(r['cell'])):r for r in csvrows(src/'B_unet.csv')}
    for i in TEST:
        a=src/f'unet-{i}.npz'
        assert sha(a)==seal['log'][f'unet-{i}']['hash']
        p=dict(np.load(a,allow_pickle=False))
        same,ok=register_units(i,stack[i],ref)
        ids={k:j for j,k in enumerate(p['ix'])}
        for r in csvrows(src/'A_unet.csv'):
            if r['image']!='STO'+str(i):continue
            k=int(r['cell']);b=lookup.get((r['image'],k))
            if b is None or b['center']!=r['center']:continue
            center=int(r['center'])
            v=displacement(p['v'][p['filtered'][[center]],:2])[0]*15.625
            estimate,bound=p['full'][ids[center]]
            assert abs(float(r['smooth_err'])-norm(v-va[k]))<1.e-7
            assert abs(float(b['smooth_err'])-norm(v-vb[k]))<1.e-7
            if not ok[k]:continue
            e=v-same[k]
            drift=same[k]-va[k]
            assert np.allclose(v-va[k],e+drift)
            records.append(dict(image=int(i),cell=k,center=center,exact=int(r['exact']=='1' and b['exact']=='1'),
                    estimate=estimate,bound=bound,within=norm(e),A=norm(v-va[k]),B=norm(v-vb[k]),
                    difference=norm(drift),cross=2*float(e@drift),avgdiff=norm(va[k]-vb[k]),
                    amplitude=norm(v),height=ref['pa'][ref['ia'][k,0],2],single_x=same[k,0],single_y=same[k,1],vx=v[0],vy=v[1]))
    return records

def summarize(records,out):
    block={(r['image'],r['cell']):r for r in records}
    ids=sorted(set.intersection(*[{r['cell'] for r in records if r['image']==t and r['exact']} for t in TEST]))
    if len(ids)<100:raise ValueError('Too few shared cells to assess the reference change.')
    groups=[]
    query=[]
    arms=[]
    for f,t in enumerate(TEST):
        nxt=int(TEST[(f+1)%5])
        rr=[block[t,k].copy() for k in ids]
        other=[block[nxt,k] for k in ids]
        def vec(rows):
            return np.array([[r['vx'],r['vy']] for r in rows])
        def fit(rows):return np.array([[r['single_x'],r['single_y']] for r in rows])
        V=vec(rr)
        pair=norm(V-vec(other))
        placebo=norm(V-fit(other))
        mid=np.median([r['height'] for r in rr])
        for i,r in enumerate(rr):
            r.update(placebo=placebo[i],paired=pair[i],brightness='lower' if r['height']<mid else 'higher')
        query.extend(rr)
        p=dict(np.load(src/f'unet-{t}.npz',allow_pickle=False))
        ix={int(o):j for j,o in enumerate(p['ix'])}
        targets={k:np.array([r[k]for r in rr])for k in ['within','A','B','placebo']}
        methods=[k for k in p if k not in ('u','v','raw','filtered','ix','complete')]
        for method in methods:
            pred,radius=p[method][[ix[r['center']] for r in rr]].T
            for key,err in targets.items():
                arms.append(dict(image=int(t),method=method,target=key,n=len(rr),mae=abs(err-pred).mean(),
                                 hits=int((err<=radius).sum()),coverage=np.mean(err<=radius),
                                 loss=np.maximum(.9*(err-radius),.1*(radius-err)).mean(),all501=np.sum(err<=radius)/501))
        bound=np.array([r['bound']for r in rr])
        stats=dict(frame=int(t),n=len(rr),same=np.mean(targets['within']<=bound),
            placebo=np.mean(placebo<=bound),within_rms=np.sqrt(np.mean(targets['within']**2)),
            cross=np.mean([r['cross'] for r in rr]),mse=np.mean(targets['A']**2))
        for name in ['A','B']:
            y=targets[name]
            for label,margin in [('original',0.),('repeat',pair),('uniform',pair.mean()),('permuted',np.roll(pair,1))]:
                upper=bound+margin
                stats[name+'_'+label]=np.mean(y<=upper)
                stats[name+'_'+label+'_loss']=np.maximum(.90*(y-upper),.10*(upper-y)).mean()
        stats.update(original_width=bound.mean(),paired_width=bound.mean()+pair.mean())
        for label in ('lower','higher'):
            v=fit([r for r in rr if r['brightness']==label])
            stats[label+'_x'],stats[label+'_y']=v.mean(0)
        groups.append(stats)
    table(out/'paired.csv',query)
    table(out/'arms.csv',arms)
    table(out/'frames.csv',groups)
    pooled={k:float(np.mean([r[k]for r in groups])) for k in groups[0] if k!='frame'}
    assert np.isclose(pooled['mse'],pooled['within_rms']**2+np.var([r['within_rms']for r in groups])+pooled['cross']+np.mean([r['difference']**2 for r in query]))
    pooled['n_cells']=len(ids);pooled['first_pass']=len(records)
    pooled['each_gain']=all(r['same']-max(r['A_original'],r['B_original'])>=.10 for r in groups)
    pooled['closure']=abs(pooled['cross'])/pooled['mse']
    pooled['strong']=bool(pooled['each_gain'] and .85<=pooled['same']<=.95 and sum(.85<=r['same']<=.95 for r in groups)>=4 and pooled['placebo']<.75 and pooled['closure']<=.2)
    wins=0
    for t in TEST:
        group={r['method']:r for r in arms if r['image']==t and r['target']=='within'}
        wins+=int(all(group['full'][m]<group['amplitude'][m] for m in ['mae','loss']))
    pooled['wins_against_amplitude']=wins
    pooled['forecast_recovery']=bool(wins>=4 and pooled['each_gain'] and pooled['same']>pooled['placebo']+.1)
    with (out/'summary.json').open('x') as h:json.dump(pooled,h,indent=2)
    print(pooled)

if __name__=='__main__':
    lock=get(base/'Lock.json')
    for f,v in lock['code'].items():assert sha(base/f)==v
    for f,v in lock['prior'].items():assert sha(u/f)==v
    output=Path(sys.argv[2]);output.mkdir(exist_ok=False)
    stack=np.load(sys.argv[1],allow_pickle=False)
    values=collect(stack)
    table(output/'available.csv',values)
    summarize(values,output)
