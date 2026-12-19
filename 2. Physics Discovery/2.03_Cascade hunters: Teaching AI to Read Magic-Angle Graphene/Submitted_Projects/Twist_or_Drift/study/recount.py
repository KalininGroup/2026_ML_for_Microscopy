"""Exact angle and dielectric counts for the overlapping paired and independent-estimator checks."""
import argparse,json
from pathlib import Path
import numpy as np
from tile_score import counts

def compress(source):
    raw=json.loads(source.read_text())['samples']
    compact={}
    for key,rows in raw.items():
        rows=[r for r in rows if r['left_V'] is not None]
        assert [(d['bias_limit_mV'],d['left_V']) for d in rows]==[(b,l) for b in (40,30,20,10) for l in range(-32,17)]
        compact[key]={}
        for field in ('profiled','fixed'):
            first=rows[0][field]['survey']
            assert all(d[field]['survey']==first for d in rows)
            compact[key][field]=dict(survey=first,targets=[d[field]['target'] for d in rows])
    assert len(compact)==8
    return compact

def recount(compact,frozen,windows):
    result={}
    def one(name,record):
        array=np.array(record['targets'])
        z=counts(array[:,0],record['survey'][0],name)
        z['eps10']=int((array[:,1]==10).sum())
        z['theta_mean']=float(np.round(array[:,0].mean(),8))
        return z
    for name,val in compact.items():
        result[name]={k:one(name,rec) for k,rec in val.items()}
        if name.startswith('native'):
            assert np.array_equal(np.array(val['profiled']['targets'])[:,0].reshape(4,49),windows[name]['angles'])
            assert val['profiled']['survey'][0]==windows[name]['survey']
    assert len(set((row['spectrum'],row['crop']) for row in frozen))==len(frozen)==72
    for name in ('qmc','ipt104','ipt105','ipt106'):
        rows={r['crop']:r for r in frozen if r['spectrum']==name}
        label='second_'+name
        result[label]={}
        for method in ('map','pred'):
            targets=[rows['b%d_g%d'%(b,g)][method] for b in (40,30,20,10) for g in (-32,-16,0,16)]
            result[label][method]=one(name,dict(survey=rows['survey'][method],targets=targets))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--source',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    packet=a.folder/'counterfactuals.json'
    if a.source:
        assert not a.verify
        compact=compress(a.source)
    else:compact=json.loads(packet.read_text())['calls']
    frozen=[json.loads(line) for line in (a.folder/'second.jsonl').read_text().splitlines()]
    stats=recount(compact,frozen,json.loads((a.folder/'windows.json').read_text()))
    out=dict(axes=dict(bias_half_mV=[40,30,20,10],left_gate_V=list(range(-32,17)),width_V=16),calls=compact,statistics=stats)
    if a.verify:assert out==json.loads(packet.read_text())
    else:packet.write_text(json.dumps(out,allow_nan=False,sort_keys=True)+'\n')
    for key,dd in stats.items():
        if key.startswith(('second','native')):
            print(key,'change / two steps / outside / eps10', {k:[v['changed'],v['two_steps'],v['outside'],v['eps10']] for k,v in dd.items()})
if __name__=='__main__':main()
