"""Descriptive subgroup evaluation on 51 fresh materials and 20 earlier materials."""
import argparse, csv
from evaluate import Path, observations, json, np, digest, SEED, RENDERERS, summary, save
from novel import design


def report(a,fov):
    parts=design()
    tags={(t,e,r):split for split,group in parts.items() for t,e,r in group}
    assert len(parts['dev'])==20 and len(parts['confirm'])==51
    tokens=[]; rows=[]
    for f in observations(a.root,'physics',fov):
        info=json.loads(f.with_suffix('.json').read_text())
        assert info['sha256']==digest(f.read_bytes()) and info['stage']=='physics' and info['seed']==SEED['physics']
        tokens.append(info['sha256'])
        for (k,arm,render),extent in zip(info['jobs'],info['extent'],strict=True):
            assert arm=='unaltered'
            truth=info['labels'][k]
            t,e,r=(int(x) for x in np.rint(np.multiply(truth,[100,1,10])))
            assert info['split'][k]==tags[t,e,r]
            rows.append((info['rep'],k,render,tags[t,e,r],truth,*extent[:2]))
    assert len(rows)==568 and {v[:3] for v in rows}=={(i,k,r) for i in range(4) for k in range(71) for r in RENDERERS}
    truth=np.array([v[4] for v in rows])
    with np.load(a.estimate/('physics_fov%d.npz'%fov),allow_pickle=False) as rec:
        assert rec['sha256'].tolist()==tokens
        assert str(rec['lock'])==digest((a.estimate/('frozen_fov%d.json'%fov)).read_bytes())
        obs={k:rec[k] for k in rec.files if k not in ('sha256','lock') and not k.endswith('_confidence')}
        assert all(v.shape==truth.shape and np.isfinite(v).all() for v in obs.values())
    groups={}
    with (a.out/('physics_rows_%d.csv'%fov)).open('w',newline='') as fh:
        writer=csv.writer(fh,lineterminator='\n')
        writer.writerow(['rep','index','render','subset','clipped','max_distance']+[k+'_'+v for k in ['target']+list(obs) for v in ['theta','eps','ratio']])
        for i,v in enumerate(rows):
            writer.writerow([*v[:4],*v[5:],*v[4],*[num for pred in obs.values() for num in pred[i]]])
    for tag in ['dev','confirm','all']:
        for render in ['all',*RENDERERS]:
            ix=np.array([(tag=='all' or tag==v[3]) and (render=='all' or render==v[2]) for v in rows])
            stats=summary(truth,obs,ix)
            assert ix.sum()==(71 if tag=='all' else len(parts[tag]))*(8 if render=='all' else 4)
            if render=='all':
                print(fov,tag,int(ix.sum()),{k:[m['fail'],round(m['mae'][0],5)] for k,m in stats['models'].items()})
            if tag==render=='all':
                base=json.loads((a.out/('physics_fov%d.json'%fov)).read_text())
                assert stats==base['all']
            groups[tag+'_'+render]=stats
    save(a.out/('physics_groups_%d.json'%fov),groups)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','estimate','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    for fov in (0,3):report(a,fov)
