"""Check stop certificates and explicitly account for unreached states."""
from bounded import admissible,possible,key,Path,csv,json,store,design,PILOT,argparse
def check(root,subset=False):
    stages={}
    for t,e,r,T in design('paired'):
        if T!=6.:continue
        point=(t,e,r)
        name=key(t,e,r,.33)
        folder=root/name
        f=folder/'finished.json'
        if not f.exists():f=folder/'no_convergence.json'
        if subset and not f.exists():continue
        d=json.loads(f.read_text())
        assert (d['theta'],d['eps'],d['w0w1'],d['T'])==(t/100,e,r/10.,.33)
        with (folder/'convergence.csv').open() as fp:records=list(csv.DictReader(fp))
        assert len(records)==41
        keep=[x['converged']=='True' and abs(float(x['solver_nu'])-float(x['nu']))<.0002 for x in records]
        reached=[x.get('attempted','True')=='True' for x in records]
        if point in PILOT:
            for x in d.get('not_attempted',[]):reached[round(x*10)]=False
        candidate=admissible(keep)
        assert not any((not taken) and accepted for taken,accepted in zip(reached,keep))
        why=d.get('reason','pilot')
        if why=='certificate':
            n=d['observed']
            assert n==sum(reached) and reached==[True]*n+[False]*(41-n)
            assert d['prefix']==keep[:n] and not possible(keep[:n]) and possible(keep[:n-1])
            assert not candidate
        if d['retained']>0 and not subset:
            q=json.loads((folder/'cpu_check.json').read_text())
            assert q['states']==d['retained'] and q['max_cpu_difference']<5.e-9
        stages[name]=dict(attempted=sum(reached),accepted=sum(keep),unreached=41-sum(reached),
                          stop=why,eligible=candidate,retained=d['retained'])
    total=dict(materials=len(stages),eligible=sum(x['eligible'] for x in stages.values()),
            reached=sum(x['attempted'] for x in stages.values()),unreached=sum(x['unreached'] for x in stages.values()),
            accepted=sum(x['accepted'] for x in stages.values()),certificates=sum(x['stop']=='certificate' for x in stages.values()))
    print(total)
    assert total['reached']+total['unreached']==41*len(stages)
    return dict(totals=total,details=stages)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--subset',action='store_true')
    a=p.parse_args()
    store(a.out,check(a.root,a.subset))
