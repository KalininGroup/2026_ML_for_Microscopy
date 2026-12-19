"""Post hoc, reused data. Describe concentration, no inference at start level or parameter selection."""
import pandas as pd,numpy as np,ast,os
from pathlib import Path
D=Path(__file__).parent
P=Path(os.environ['PACK325'])
a=pd.read_csv(P/'results/focus/clean_volumes.csv')
f=a[(a.split=='date')&(a.cap==25)&(a.sigma==0)].pivot(index='volume',columns='rule',values='exact')
s=pd.read_csv(D/'return_volumes.csv').groupby(['v','date']).mean().reset_index().set_index('v')
assert len(s)==40 and np.allclose(s.final,f.agreement)
s['baseline']=f.combined
s['advantage']=s.final-s.baseline
s['without_return_advantage']=s.before-s.baseline
s['strict']=a[(a.split=='date')&(a.cap==25)&(a.rule=='agreement')].set_index('volume').strict
s['strict_previous']=a[(a.split=='date')&(a.cap==25)&(a.rule=='combined')].set_index('volume').strict
rows=[]
for subset,g in [('all',s),('omit_vol35',s.drop('vol_35')),('omit_vol35_date',s[s.date!=s.loc['vol_35','date']]),('vol35',s.loc[['vol_35']])]:
    rows.append({'subset':subset,'n':len(g),'wins':int((g.advantage>0).sum()),**g[['baseline','before','final','net','advantage','without_return_advantage','strict','strict_previous']].mean().to_dict()})
df=pd.DataFrame(rows)
df.to_csv(D/'omit_volume.csv',index=False)
print(df.round(5).to_string(index=False))
out=[]
for i in [0,1,2]:
    d=pd.read_csv(D/f'check_{i}.csv')
    d['r']=d.offset.map(lambda x:np.linalg.norm(ast.literal_eval(x)[1:]))
    d['range']=pd.cut(d.r,[0,2,4,10],right=False)
    d['opposite']=(d.search>0)&(d.smooth_total<0)
    for k,g in [('all',d)]+list(d.groupby('range',observed=True)):
        good=(g[['search','multiscale','smooth_total']]>0).groupby(g.offset).mean()
        out.append(dict(archive=i,stig_radius=str(k),offsets=len(good),**good.mean().to_dict(),weak_right_total_wrong=g.opposite.groupby(g.offset).mean().mean()))
df=pd.DataFrame(out)
df.to_csv(D/'sensitivity.csv',index=False)
print(df.round(4).to_string(index=False))

