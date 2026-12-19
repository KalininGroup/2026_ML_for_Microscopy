"""Verify train/test separation, motion paths, acquired frames and matched initial positions."""
import csv,sys,json,statistics,collections
from pathlib import Path
base=Path(__file__).parent.resolve()
def write(f,rr):
    with f.open('w',encoding='utf8',newline='')as h:
        w=csv.DictWriter(h,fieldnames=rr[0],lineterminator='\n');w.writeheader();w.writerows(rr)
def run(out):
    folds=json.loads((out/'splits.json').read_bytes())
    common=collections.defaultdict(dict)
    meta={r['volume_id']:r for r in csv.DictReader((base/'volumes.csv').open(encoding='utf-8-sig'))}
    assert len(folds)==12
    logs=[]
    for group,(train,test) in folds.items():
        assert not set(train)&set(test) and sorted(train+test)==sorted(meta)
        if group.startswith('day'):
            assert not {meta[v]['acquired_date'] for v in train}&{meta[v]['acquired_date'] for v in test}
        part='day' if group.startswith('day') else 'fold'
        for line in (out/(group+'.jsonl')).read_text().splitlines():
            r=json.loads(line)
            vol=r['volume_id'];method=r['method'];cond=r['condition']
            assert r['split']==group and vol in test and vol not in train
            p=list(r['start_offset'])
            start=tuple(p)
            h=int(meta[vol]['grid_size'])//2
            assert max(map(abs,p))<=h and r['steps']==len(r['path'])+1<=50
            for j,(cmd,obs) in enumerate(r['path']):
                expected=[i+a for i,a in zip(p,cmd)]
                if cond=='clamp':expected=[min(h,max(-h,i))for i in expected]
                p=[i+a for i,a in zip(p,obs)]
                assert p==expected
                if max(map(abs,p))>h+2:assert j==len(r['path'])-1 and cond=='open'
            assert p==r['final_offset'] and r['final_distance']==sum(map(abs,p))
            status='left_area' if max(map(abs,p))>h+2 else 'success' if p==[0,0,0] else 'wrong_stop'
            assert status==r['outcome'] and (status=='success')==r['success']
            row=dict(split=group,section=part,condition=cond,volume=vol,controller=method,z=start[0],x=start[1],y=start[2],stop=status,images=r['steps'],remaining=r['final_distance'])
            key=(part,cond,vol,method)
            assert start not in common[key]
            common[key][start]=row
            logs.append(row)
    for (part,cond,v,m),x in list(common.items()):
        assert len(x)==32 and set(x)==set(common['fold','open',v,'gradient'])
        if part=='day':
            common[part,cond,v,'gradient']=common['fold',cond,v,'gradient']
    assert len(logs)==40*32*2*(5+4) and len(common)==800
    write(out/'episodes.csv',logs)
    rows=[]
    for (part,cond,v,m),q in sorted(common.items()):
        j=next(k for k in folds if k.startswith(part) and v in folds[k][1])
        outcomes=collections.Counter(z['stop'] for z in q.values())
        rows.append(dict(section=part,condition=cond,volume=v,split=j,method=m,n=32,correct=outcomes['success'],wrong=outcomes['wrong_stop'],exit=outcomes['left_area'],
            early=sum(z['stop']=='success' and z['images']<=25 for z in q.values()),images=statistics.mean(z['images']for z in q.values())))
    write(out/'fields.csv',rows)
    summary=[]
    for part in ['fold','day']:
        for cond in ['clamp','open']:
            for m in ['gradient','ong','map','learned','hybrid']:
                x=[r for r in rows if r['section']==part and r['condition']==cond and r['method']==m]
                assert len(x)==40
                z=dict(section=part,condition=cond,method=m,n=1280,**{k:sum(r[k]for r in x)for k in ['correct','wrong','exit','early']},images=statistics.mean(r['images']for r in x))
                summary.append(z)
                print(part,cond,m,z['correct'],z['wrong'],z['exit'],round(z['images'],2))
    write(out/'overall.csv',summary)
if __name__=='__main__':run(Path(sys.argv[1])if len(sys.argv)>1 else base/'controller-results')
