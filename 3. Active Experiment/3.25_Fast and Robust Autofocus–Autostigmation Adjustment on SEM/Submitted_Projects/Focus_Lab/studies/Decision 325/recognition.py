"""Descriptive decomposition only. Reaching a location is visible to the scorer, never to the controller."""
from common import *
import pandas as pd
def main():
    stack=[]
    for v in VOLS:
        q=pd.read_csv(D/'budgets'/(v+'.csv.gz'),keep_default_na=False)
        q=q[(q.split=='volume')&q.rule.isin(['agreement','combined','ppo'])&q.cap.isin([20,25])].copy()
        q['never']=~q.seen
        q['passed_through']=q.seen&~q.forced
        q['at_timeout']=q.forced&~q.exact
        assert (q[['never','passed_through','at_timeout','exact']].sum(axis=1)==1).all()
        stack.append(q.groupby(['v','fold','date','rule','cap'])[['never','passed_through','at_timeout','exact','requests','seen']].mean().reset_index())
    a=pd.concat(stack)
    a.to_csv(D/'recognition_by_volume.csv',index=False)
    summary=a.groupby(['rule','cap'])[['never','passed_through','at_timeout','exact','requests','seen']].mean()
    summary.to_csv(D/'recognition.csv')
    print(summary.round(6).to_string())
    z=a[(a.cap==20)&a.rule.isin(['agreement','ppo'])]
    z=z.pivot_table(index='v',columns='rule',values=['exact','seen','passed_through','at_timeout'])
    for k in ('exact','seen','passed_through','at_timeout'):
        r=z[k].agreement-z[k].ppo
        print(k,'mean',round(r.mean(),6),'median',round(r.median(),6),'min',round(r.min(),6),'max',round(r.max(),6))
if __name__=='__main__':main()

