from common import *
import pandas as pd
def compare():
    frame=pd.read_csv(D/'cap_volumes.csv')
    x=frame[frame.rule=='agreement']
    rows=[]
    for split in ('date','volume'):
        a=x[x['split']==split]
        for k in (8,10,12,15,16,20,25):
            d=a[a.cap==k].set_index(['v','date','fold'])
            prev=a[a.cap==25].set_index(['v','date','fold'])
            old=frame[(frame.rule=='combined')&(frame['split']==split)&(frame.cap==k)].set_index(['v','date','fold'])
            diff=d.exact-prev.exact
            allrow=dict(split=split,cap=k,exact=d.exact.mean(),strict=d.strict.mean(),exit=d.exit.mean(),requests=d.requests.mean(),penalty=d.penalized.mean(),versus_25=diff.mean(),cost_diff=d.requests.mean()-prev.requests.mean(),vs_combined=d.exact.mean()-old.exact.mean(),weak=d.exact.loc[['vol_14','vol_16','vol_21','vol_24','vol_35']].mean())
            rows.append(allrow)
    t=pd.DataFrame(rows);t.to_csv(D/'comparison_caps.csv',index=False)
    print(t[t.cap>=15].round(4).to_string(index=False))
    print(frame[(frame.cap==20)&(frame['split']=='date')&frame.v.isin(['vol_14','vol_16','vol_21','vol_24','vol_35'])].pivot_table(index='v',columns='rule',values='exact').round(3))
    print(frame[(frame.cap==20)&(frame['split']=='volume')].pivot_table(index='fold',columns='rule',values='exact').round(3))
if __name__=='__main__':compare()

