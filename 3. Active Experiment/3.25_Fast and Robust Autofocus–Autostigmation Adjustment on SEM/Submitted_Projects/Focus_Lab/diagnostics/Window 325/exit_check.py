"""After scoring, identify the operation that requested the first unsupported point."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import *
from collections import Counter
class Trace(Recorded):
    def __init__(self,*args):
        super().__init__(*args)
        self.stage='first pair'
        self.count=0
    def jump(self,origin):
        j=super().jump(origin)
        self.count+=1
        self.stage='first jump' if self.count==1 else 'second jump'
        self.last=j
        return j
    def go(self,x):
        super().go(x)
        if self.stage.endswith('jump'):
            self.stage='search' if self.count==2 or self.last==Z else 'second pair'
def replay(d):
    tr,te=partitions()['day'+d]
    m=train(tr);m.n_jobs=1;rows=[]
    for v in te:
        sc,js=build(read(v),m)
        with np.load(OUT/(v+'-wall.npz'))as f:
            names=f['arms'].tolist();a=f['results'];coords=f['locations']
        def hit(side,name,j):
            row=a[side,names.index(name),j];return int(all(row[:3]==0) and row[-1]!=2)
        j=0
        for c,qs,ref,w in layouts(half(v),'wall'):
            for q in qs:
                r=a[1,names.index('learn'),j]
                assert tuple(coords[j])==(*c,*q)
                if r[-1]==2:
                    ep=Trace(q,w,sc,js)
                    trial=run_arm(ep,'learn',None)
                    assert np.array_equal(trial,r)
                    rows.append(dict(v=v,date=d,index=j,stage=ep.stage,charge=trial[3],full_hit=hit(0,'learn',j),
                         known_hit=hit(1,'safeH',j),search_hit=hit(1,'tuned',j)))
                j+=1
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4)as pool:logs=sum(pool.map(replay,days),[])
    assert not any(x['stage']=='first pair' for x in logs)
    assert sum(x['full_hit']for x in logs)==11367
    table(OUT/'exit_stage.csv',logs)
    for group in (logs,[x for x in logs if x['full_hit']],[x for x in logs if x['search_hit']]):
        print(len(group),Counter(x['stage'] for x in group),'known hybrid exact',sum(x['known_hit']for x in group))
