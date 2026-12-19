"""Stand-alone, read-only replay arithmetic. No model or simulator required.
Verifies signed effects from raw movements, grouping, hashes, and the decision.
"""
from pathlib import Path
import csv,gzip,hashlib,math,json,statistics,collections
wd=Path(__file__).resolve().parent
r=wd/'results'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):
    with (gzip.open(f,'rt',newline='') if f.suffix=='.gz' else f.open(newline=''))as h:
        return list(csv.DictReader(h))
def check():
    lock=wd/'protocol.lock.json'
    j=json.loads(lock.read_bytes())
    for name,value in j['code'].items():assert sha(wd/name)==value,name
    for name,value in j['inputs'].items():assert sha(wd/'inputs'/name)==value,name
    cert=json.loads((r/'verification.json').read_bytes())
    assert cert['lock']==sha(lock)
    bydate=collections.defaultdict(list);counts=collections.Counter();pooled=collections.Counter()
    total=0;ep_count=0;native=0
    table={(x['volume'],int(x['index'])):x for x in rows(r/'primary_pairs.csv')}
    for fold in cert['folds']:
        date=fold['date']
        assert not set(fold['train'])&set(fold['test']) and len(fold['train'])+len(fold['test'])==40
        for v in fold['test']:
            aud=json.loads((wd/'inputs'/v/'audit.json').read_bytes())
            assert aud['outer_read_count']==0 and aud['fit_n']==(aud['width']-2)**3-1
            g=rows(r/(v+'-first.csv.gz'))
            h=aud['width']//2;N=2*(2*h-1)**2
            assert len(g)==6*N
            by={(int(t['index']),int(t['draw'])):t for t in g}
            assert len(by)==6*N
            effects=[]
            for i in range(N):
                pair=table[v,i]
                assert date==pair['date']
                residual=[];moves=[]
                for b in [-1,0]:
                    x=by[i,b]
                    assert [x[t] for t in 'zxy']==[pair[t]for t in 'zxy']
                    q=[int(x[t])for t in 'zxy'];a=[int(x['j'+t])for t in 'zxy']
                    assert abs(q[0])==h-1 and max(map(abs,q[1:]))<h
                    residual.append(sum(abs(q[k]+a[k]) for k in range(3)))
                    moves.append(a)
                z=residual[1]-residual[0]
                assert z==int(pair['delta']) and int(pair['changed'])==(moves[0]!=moves[1])
                effects.append(z)
                counts['changed']+=int(moves[0]!=moves[1])
                counts['better' if z<0 else 'worse' if z>0 else 'tie']+=1
                total+=1
            bydate[date].append(sum(effects)/N)
            es=rows(r/(v+'-episodes.csv.gz'))
            assert len(es)==12*N
            index={}
            for e in es:
                key=(int(e['index']),int(e['draw']));x=by[key]
                pos=[int(x[t])for t in 'zxy'];trajectory=json.loads(e['moves_path'])
                assert len(trajectory)+1==int(e['cost'])<=25
                for m,cmd in enumerate(trajectory):
                    pos=[a+b for a,b in zip(pos,cmd)]
                    if m==2:assert pos==[int(x['end_'+t])for t in 'zxy']
                    if m<len(trajectory)-1:assert max(map(abs,pos))<=h+2
                assert pos==[int(e['end_'+t])for t in 'zxy']
                assert (max(map(abs,pos))>h+2)==(e['stop']=='exit')
                success=not any(pos) and e['stop'] in ('fixed','guard')
                assert int(e['hit'])==success
                index[(*key,e['arm'])]=e
                ep_count+=1
                if key[1] in (-1,0):pooled[e['arm'],key[1]]+=int(success)
            assert len(index)==12*N
            for n in rows(r/(v+'-native.csv')):
                e=index[int(n['index']),int(n['draw']),n['arm']]
                assert n['cost']==e['cost'] and (n['outcome']=='success')==bool(int(e['hit']))
                native+=1
    assert total==len(table)==3424 and ep_count==41088 and native==640
    d={k:sum(l)/len(l) for k,l in bydate.items()};assert len(d)==7
    mean=sum(d.values())/len(d)
    gate=json.loads((r/'decision.json').read_bytes())
    assert abs(gate['date_delta']-mean)<1e-10
    for row in rows(r/'date.csv'):
        if row['pair']=='draw0':assert abs(d[row['date']]-float(row['delta']))<1e-10
    keep=[(sum(d.values())-z)/6 for z in d.values()]
    agree=sum(1 for z in d.values()if z*mean>0)
    trigger=abs(mean)>=0.1 and agree>=6 and all(z*mean>0 for z in keep)
    assert trigger==gate['trigger']
    print(total,'pairs;',ep_count,'replayed trajectories;',native,'native matches')
    print('Signed effect',mean,'trigger',trigger,'counts',dict(counts))
    print('Exact by schedule and branch (-1 recorded, 0 simulated)',dict(pooled))
if __name__=='__main__':check()

