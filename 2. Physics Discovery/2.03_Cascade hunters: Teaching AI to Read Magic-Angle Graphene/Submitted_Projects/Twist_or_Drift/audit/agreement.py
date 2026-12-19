"""Descriptive post-lock comparison of predictions. It cannot score unknown targets."""
from pathlib import Path
import argparse, csv, hashlib, json, math, os
CUTS=(.021,1.0001,1.e-6)
LEVELS={'easy':1,'medium':2,'hard':3}
LOCK='65abde11f4698bbc267b43705c68a99344b6b6418c4ea90710c3c80ea8fee936'


def read(path):
    with path.open(newline='') as f:rows=list(csv.DictReader(f))
    out={r['id']:tuple(float(r[k]) for k in ('theta','eps','w0w1')) for r in rows}
    assert len(rows)==len(out)==240 and all(all(math.isfinite(x) for x in v) for v in out.values())
    return out


def agreement(a,b,groups):
    credits=weight=0
    table={}
    for level,w in LEVELS.items():
        pairs=[tuple(abs(c-d) for c,d in zip(a[i],b[i])) for i in groups[level]]
        n=len(pairs);assert n==80
        e=sum(max(x)<1.e-6 for x in pairs)
        h=sum(t<=CUTS[0] and p<=CUTS[1] and u<CUTS[2] for t,p,u in pairs)
        table[level]=dict(n=n,exact=e,within_tolerance=h)
        credits+=w*h;weight+=w*n
    return dict(by_level=table,exact=sum(z['exact'] for z in table.values()),
                within_tolerance=sum(z['within_tolerance'] for z in table.values()),
                weighted_agreement=credits/weight)


def main():
    parser=argparse.ArgumentParser()
    for k in ('entry','baseline','learned','out'):parser.add_argument('--'+k,type=Path,required=True)
    a=parser.parse_args()
    digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(a.entry)==LOCK
    x,b,l=map(read,[a.entry,a.baseline,a.learned])
    root=Path(os.environ['CASCADE_HUNTERS_DATA'])/'pseudo/test'
    assert set(x)==set(b)==set(l)=={f.name for f in root.iterdir() if f.is_dir()}
    groups={k:[] for k in LEVELS}
    for i in x:
        meta=json.loads((root/i/'meta.json').read_text())
        assert meta['id']==i
        groups[meta['level']].append(i)
    result=dict(description='Pairwise agreement after the entry was fixed. Shared mistakes are possible.',
                official_score=None,entry_sha256=LOCK,baseline_sha256=digest(a.baseline),
                learned_sha256=digest(a.learned),baseline=agreement(x,b,groups),learned=agreement(x,l,groups),
                controls=agreement(b,l,groups))
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(result['baseline'],result['learned'])


if __name__=='__main__':main()
