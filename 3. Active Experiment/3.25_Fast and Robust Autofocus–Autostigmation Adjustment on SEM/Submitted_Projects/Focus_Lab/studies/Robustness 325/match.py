"""Descriptive decomposition with all nine seed pairs per common start.
No seed-to-seed correspondence is assumed. The independent units are not runs."""
from study import *
import pandas as pd
def matched(p):
    t=pd.read_csv(p)
    g=t[(t.split=='volume')&t.arm.isin(['agreement','ppo'])]
    key=['v','cap','z','x','y','arm']
    assert g.groupby(key).size().eq(3).all()
    q=g.groupby(key)[['seen','exact','requests']].mean().unstack()
    a=q.seen.agreement;b=q.seen.ppo;x=q.exact.agreement;y=q.exact.ppo
    z=pd.DataFrame(dict(both=a*b,only_ours=a*(1-b),only_ppo=(1-a)*b,neither=(1-a)*(1-b),ours_when_both=x*b,ppo_when_both=y*a,
                         common_gain=x*b-y*a,exclusive_gain=x*(1-b)-y*(1-a),exact_gap=x-y)).reset_index()
    assert np.allclose(z.common_gain+z.exclusive_gain,z.exact_gap)
    return z.drop(columns=['z','x','y']).groupby(['v','cap']).mean().reset_index()
def main():
    q=pd.concat(matched(p)for p in sorted((D/'stops').glob('*.gz')))
    q.to_csv(D/'joint_volumes.csv',index=False)
    m=q.groupby('cap').mean(numeric_only=True)
    m['common_ours_rate']=m.ours_when_both/m.both
    m['common_ppo_rate']=m.ppo_when_both/m.both
    print(m.T.round(6));m.to_csv(D/'joint.csv')
    g=pd.read_csv(D/'graft_control.csv').groupby(['v','cap','reserve']).mean(numeric_only=True).reset_index()
    g['fold']=g.v.map({v:q['fold']for q in FOLDS for v in q['val']})
    g['gain']=g.MS-g.base
    g['improvement']=g.MS-g.stay
    g.groupby(['cap','reserve','fold'])[['base','stay','MS','gain','improvement','saved','harmed','cost']].mean().to_csv(D/'graft_folds.csv')
    print(g.groupby(['cap','reserve']).agg(improved_volumes=('gain',lambda a:sum(a>0)),worse_volumes=('gain',lambda a:sum(a<0))))
if __name__=='__main__':main()

