"""Summarize real and synthetic cross-view tests with explicit pairing and coverage."""
from pathlib import Path
import numpy as np
import argparse,json
def read(p):return json.loads(Path(p).read_text())

def difference(left,right):
    x=np.asarray(left);y=np.asarray(right)
    delta=x-y
    return dict(n=len(x),mean=float(delta.mean()),median=float(np.median(delta)),better=int((delta<0).sum()),
                worse=int((delta>0).sum()),range=[float(delta.min()),float(delta.max())])

def measurements(d):
    out={}
    for s in [10,0,20]:
        raw=read(d/('real_%02d.json'%s))
        v=raw['verification']
        assert v['config_matches']==v['config_checks'] and v['max_test_gap']<2e-6
        g=raw['geometry']
        desc={}
        for tag,r in raw['summary'].items():
            values=raw['columns'][tag]
            assert abs(np.mean(values)-r['loss'][0])<1.e-10
            assert np.allclose([np.mean(np.asarray(values)[np.asarray(g['bands'])==b]) for b in range(len(g['test']))],r['bands'][0])
            desc[tag]=dict(mean=r['loss'][0],equal_band=float(np.mean(r['bands'][0])),bands=r['bands'][0])
        alt={k:difference(desc['partner']['bands'],v['bands']) for k,v in desc.items() if k!='partner'}
        out[str(s)]=dict(test=g['test'],train=g['train'],edges=g['edges'],n_bias=g['n_bias'],
                         max_test_gap=v['max_test_gap'],methods=desc,partner_minus_by_band=alt,
                         shifts=raw['team']['partner']['values'],registered_checks=v['config_checks'])
    return out

def synth(d,real):
    out={}
    for mode in ('nearest','linear'):
        rec=[read(f) for f in sorted((d/mode).glob('s*.json'))]
        ids=sum([z['parent'] for z in rec],[])
        assert ids==list(range(86))
        assert not any(a==b for z in rec for a,b in zip(z['parent'],z['wrong']))
        values={k:np.asarray(sum([z['summary'][k]['loss'] for z in rec],[])) for k in rec[0]['summary']}
        agg={k:dict(mean=float(np.mean(v)),median=float(np.median(v)),minimum=float(v.min()),maximum=float(v.max()),
                    q05=float(np.quantile(v,.05)),q95=float(np.quantile(v,.95)),loss=v.tolist()) for k,v in values.items()}
        contrast={k:difference(values['partner'],values[k]) for k in values if k!='partner'}
        # The advantage of partner over the physics fit, positive for better transfer.
        delta=values['physics']-values['partner']
        observed=real['10']['methods']['physics']['mean']-real['10']['methods']['partner']['mean']
        clipped={k:sum(sum(u>0 for u in z[k]) for z in rec) for k in
                 ('target_outside','partner_source_outside','neighbour_source_outside')}
        out[mode]=dict(n=len(ids),methods=agg,partner_minus=contrast,clipped=clipped,physics_minus_partner_real=observed,
                       physics_minus_partner_exceeds=int((delta>=observed).sum()),neighbour=sum([z['wrong'] for z in rec],[]))
    return out

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--root',type=Path,required=True)
    a.add_argument('--real',action='store_true')
    w=a.parse_args()
    out={}
    for key in ('wong2020','oh2021'):
        p=w.root/key
        real=measurements(p)
        out[key]=dict(real=real)
        if not w.real:out[key]['simulation']=synth(p,real)
    name='real_only.json' if w.real else 'combined.json'
    (w.root/name).write_text(json.dumps(out,sort_keys=True,allow_nan=False)+'\n')
    print(name)
