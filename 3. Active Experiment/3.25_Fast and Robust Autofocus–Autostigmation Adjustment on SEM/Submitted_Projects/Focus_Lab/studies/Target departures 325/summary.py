from modes import *
import pandas as pd
def verify():
    net,matrix=loadmodel()
    rows=[]
    for p in sorted((D/'records').glob('*.jsonl')):
        bank={}
        with gzip.open(p.with_suffix('.csv.gz'),'rt')as f:
            for a in csv.DictReader(f):
                k=tuple(int(a[c])for c in ['j','mag','z','x','y','i'])
                assert k not in bank
                bank[k]=np.array([[float(a[t+str(i)])for i in range(19)] for t in ('f','d')])
        used=set()
        for line in p.read_text().splitlines():
            v=json.loads(line);start=tuple(v['start']);name=v['name'];j=v['j']
            assert start==starts()[j] and p.stem==v['field']
            seen=[]
            def request(mag,pos,i,digital=False):
                assert i==len(seen)
                k=(j,mag,*pos,i)
                seen.append(k);used.add(k)
                return bank[k][int(digital)]
            result=execute(start,name,request,net,matrix)
            for k in ['path','travel','exact','requests','total','err','end']:assert result[k]==v[k]
            a=np.array(decode(v['path']))
            assert (np.count_nonzero(a,axis=1)==1).all() and abs(a).max()<=2 and abs(a).sum()==v['travel']
            seq=np.cumsum([start]+decode(v['path']),axis=0)
            mag,short,kind=arm(name)
            assert len(seen)==v['total']==len(seq)+2*int(short)
            if short:
                assert seen[0][1]==seen[-1][1]==250000
                assert seen[0][2:5]==seen[1][2:5] and seen[-1][2:5]==seen[-2][2:5]
            assert all(s[1]==mag for s in seen[int(short):int(short)+len(seq)])
            assert list(seq[-1])==v['end']
            hits=np.flatnonzero((seq==0).all(1))
            rows.append(dict(field=p.stem,j=j,name=name,visited=int(len(hits)>0),left=int(len(hits)>0)-v['exact'],
                 exact=v['exact'],total=v['total'],travel=v['travel'],err=v['err'],at20=int(v['exact'] and v['total']<=20)))
        assert used==set(bank)
    f=pd.DataFrame(rows)
    assert len(f)==8*16*len(names) and not f.duplicated(['name','field','j']).any()
    f.to_csv(D/'verified.csv',index=False)
    g=f.groupby(['field','name']).mean(numeric_only=True).drop(columns=['j'])
    g.to_csv(D/'by_field.csv')
    s=g.groupby('name').mean();s.to_csv(D/'means.csv')
    print(s.round(4).to_string())
    print(g.exact.unstack('name').to_string())
    t=f.pivot(index=['field','j'],columns='name',values='exact')
    result=[]
    for n in names:
        if n=='switch':continue
        d=t['switch']-t[n];block=d.groupby(level=0).mean()
        drop=[block.drop(i).mean()for i in block.index]
        result.append(dict(baseline=n,gap=d.mean(),wins=(d>0).sum(),losses=(d<0).sum(),positive=(block>0).sum(),omit_min=min(drop),omit_max=max(drop)))
    save('paired.csv',result);print(pd.DataFrame(result).round(4).to_string(index=False))
if __name__=='__main__':lockcheck();verify()

