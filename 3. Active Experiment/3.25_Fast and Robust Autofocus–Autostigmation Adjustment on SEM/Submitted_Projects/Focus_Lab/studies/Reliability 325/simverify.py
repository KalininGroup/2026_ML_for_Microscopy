from sim325 import *
import pandas as pd
def main():
    checks()
    net,m=loadmodel()
    rows=[]
    for f in sorted((R/'sim').glob('*.gz')):
        with gzip.open(f,'rt')as h:
            for j,line in enumerate(h):
                a=json.loads(line);meta=a['meta'];idx=meta['idx'];site=meta['site']
                assert a['j']==j
                data={tuple(x['key']):x for x in a['frames']};consumed=set()
                assert len(data)==len(a['frames'])
                def get(pos,i,g):
                    k=(*pos,i,g);consumed.add(k);r=data[k]
                    assert r['seed']==64100000+idx*100000+site*10000+j*100+i and len(r['hash'])==64
                    return r
                s=starts(site+100)[j]
                for r in a['runs']:
                    q=method(s,get,net,m,r['arm'],a['timing'])
                    assert json.loads(json.dumps(q))==r
                    seq=np.array([v[0]for v in r['actions']])
                    steps=np.abs(np.diff(seq,axis=0))
                    assert np.max(steps)<=2 and ((steps>0).sum(axis=1)<=1).all()
                    assert int((steps.sum(axis=1)==0).sum())==int(r['repeat']>0)
                    assert r['travel']==steps.sum() and len(seq)+2==r['images']<=25
                    assert r['visited']==int((seq==0).all(axis=1).any()) and r['exact']==int(not seq[-1].any())
                    rows.append(dict(field=meta['field'],site=site,start=j,**{k:r[k]for k in ('arm','exact','visited','images','travel','repeat')},focus=int(seq[-1,0]==0),stig=int(not seq[-1,1:].any()),lower=sum(q[2]==2 for q in r['actions'])))
                assert consumed==set(data)
    df=pd.DataFrame(rows);assert len(df)==1080 and not df.duplicated(['field','site','start','arm']).any()
    df.to_csv(R/'sim_results.csv',index=False)
    sg=df.groupby([np.where(df.field=='paper','paper','other'),'arm']).agg(n=('exact','size'),exact=('exact','sum'),visited=('visited','sum'),focus=('focus','sum'),stig=('stig','sum'),images=('images','mean'),travel=('travel','mean'),lower=('lower','sum'))
    sg.to_csv(R/'sim_summary.csv');print(sg.round(3))
    x=df.pivot(index=['field','site','start'],columns='arm',values='exact')
    t=x.groupby(level=[0,1]).sum();t.to_csv(R/'sim_fields.csv')
    p=x.loc['paper'];wins=(t.loc['paper']['repeat']>t.loc['paper']['full']).sum()
    print('repeat vs full',int((p['repeat']>p.full).sum()),int((p['repeat']<p.full).sum()),'fields won',wins)
if __name__=='__main__':main()

