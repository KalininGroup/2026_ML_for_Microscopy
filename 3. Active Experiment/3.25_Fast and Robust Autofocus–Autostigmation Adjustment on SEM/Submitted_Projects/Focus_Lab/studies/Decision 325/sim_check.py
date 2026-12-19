from common import *
import pandas as pd
def summary():
    reports=[]
    for step in (1.5,3,4.5):
        d=D/'sim'/str(step)
        for p in sorted(d.glob('*.csv')):
            a=pd.read_csv(p)
            assert len(a)==64
            row=json.loads(p.with_suffix('.json').read_text())
            x=np.array([v[2]for v in row['diagnostic']])
            margin=x[0]-x[1:].max(axis=0)
            for s in a.itertuples():
                q=np.array([s.z,s.x,s.y])
                for act in decode(s.path):q+=np.array(act)
                assert abs(q).sum()==s.error and len(s.path)//2+1==s.requests and s.requests<=25
                assert (s.error==0)==(s.outcome=='success')
            a['exact']=a.outcome=='success'
            a['improved']=a.error<a[['z','x','y']].abs().sum(1)
            for arm,block in a.groupby('rule'):
                assert len(block)==len(block.drop_duplicates(['z','x','y']))==16
                reports.append(dict(field=a.field.iloc[0],mag=int(a.mag.iloc[0]),step=step,rule=arm,exact=block.exact.mean(),budget=block.requests.mean(),improved=block.improved.mean(),error=block.error.mean(),ms_drop=margin[0],fourier_drop=margin[1]))
    s=pd.DataFrame(reports);assert len(s)==96
    s.to_csv(D/'sim_checks.csv',index=False)
    print(s.groupby(['step','rule'])[['exact','budget','improved','error']].mean().round(4))
    print(s.query("rule=='agreement' and step==3")[['field','mag','exact','ms_drop','fourier_drop']].round(4))
if __name__=='__main__':summary()

