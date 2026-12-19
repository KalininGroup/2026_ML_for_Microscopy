"""Quick offline verification, standard library only. Use --paths to rescore main traces."""
from pathlib import Path
import math,csv,gzip,statistics,hashlib,sys,json
root=Path(__file__).resolve().parent
def check(ok,msg):
    if not ok:raise SystemExit('Failed '+msg)
def rows(p):
    with (root/p).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def score(p,split,rule,cap):
    records=[r for r in rows(p)if r['split']==split and r['rule']==rule and int(r['cap'])==cap]
    check(len(records)==(33 if split=='dual'else 40),'volume coverage')
    return tuple(statistics.fmean(float(r[key])for r in records)for key in ['exact','strict','exit','requests','success_at_20'])
def proof():
    manifest=json.loads((root/'manifest.json').read_text())
    for name,want in manifest.items():
        p=(root/name).resolve()
        check(p.is_relative_to(root)and p.is_file(),name)
        with p.open('rb')as f:check(hashlib.file_digest(f,'sha256').hexdigest()==want,name)
    print(len(manifest),'file digests verified')
    a='results/focus/clean_volumes.csv'
    target=score(a,'date','agreement',25)
    ref=score(a,'date','combined',25)
    check(abs(target[0]-.842406275128415)<1e-12,'date exact')
    check(abs(ref[0]-.8049582310131005)<1e-12,'reference')
    for split,cap in [('date',25),('dual',25),('volume',25),('volume',50)]:
        exact,strict,exit_rate,requests,by20=score(a,split,'agreement',cap)
        print(f'{split:8} {cap}  exact {exact:.2%}   strict {strict:.2%}   exits {exit_rate:.2%}   requests {requests:.3f}   by 20 {by20:.2%}')
    joint=[r for r in rows('results/agreement/per_volume_seed.csv')if r['split']=='date'and r['fixed']=='0'and r['stratum']=='magnitude']
    check(len(joint)==120 and sum(int(r['n'])for r in joint)==76038,'matched grid coverage')
    check(abs(statistics.fmean(float(r['chosen_exact'])for r in joint)-target[0])<1e-12,'counterfactual parity')
    perday=[statistics.fmean(float(r['delta_exact'])for r in joint if r['date']==date)for date in set(r['date']for r in joint)]
    check(len(perday)==7 and min(perday)>0,'date effects')
    print('Matched gain',round(100*statistics.fmean(float(r['delta_exact'])for r in joint),4),'percentage points on average, positive on all seven dates')
    print('These checks reproduce archived statistics. They do not establish specimen independence.')
def paths():
    starts={}
    for r in rows('data/starts.csv'):starts.setdefault(r['volume'],set()).add(tuple(int(r[c])for c in 'zxy'))
    count=0;by={}
    for v,possible in sorted(starts.items()):
        h=max(s[0]for s in possible)
        check(len(possible)==(2*h+1)**3,v)
        with gzip.open(root/'results/focus/clean'/(v+'.csv.gz'),'rt')as f:
            reader=csv.reader(f)
            header=next(reader);ix={k:header.index(k)for k in header}
            seen={}
            for r in reader:
                if r[ix['split']]!='date'or r[ix['cap']]!='25'or r[ix['rule']]not in ('agreement','combined'):continue
                key=r[ix['rule']],int(r[ix['seed']]);pt=tuple(int(r[ix[k]])for k in 'zxy')
                z,x,y=pt;path=bytes.fromhex(r[ix['path']])
                check(len(path)+1==int(r[ix['requests']])<=25,'cap')
                ext=0;edge=0
                for d in path:
                    check(edge<=h+2,'continued after exit')
                    i,j,k=d//25-2,(d//5)%5-2,d%5-2
                    check((i!=0)+(j!=0)+(k!=0)==1 and max(abs(i),abs(j),abs(k))<=2,'action')
                    z+=i;x+=j;y+=k;edge=max(abs(z),abs(x),abs(y));ext+=h<edge<=h+2
                out='left_area'if edge>h+2 else 'success'if (z,x,y)==(0,0,0)else 'wrong_stop'
                check(out==r[ix['outcome']]and ext==int(r[ix['synthetic']]),'outcome')
                bucket=seen.setdefault(key,{})
                check(pt not in bucket,'duplicate')
                bucket[pt]=(int(out=='success'),len(path)+1)
                count+=1
        check(len(seen)==6,'seed count')
        for (arm,seed),block in seen.items():
            check(set(block)==possible,'start coverage')
            by[arm,seed,v]=tuple(map(statistics.fmean,zip(*block.values())))
    check(count==152076,'trace count')
    for arm in ['combined','agreement']:
        expected=score('results/focus/clean_volumes.csv','date',arm,25)
        actual=list(map(statistics.fmean,zip(*(val for k,val in by.items()if k[0]==arm))))
        check(abs(actual[0]-expected[0])<1e-12 and abs(actual[1]-expected[3])<1e-12,'reconstructed scores')
    print(count,'paths rescored, all final positions, commands and charges matched')
if __name__=='__main__':
    proof()
    if '--paths'in sys.argv:paths()
