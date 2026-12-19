"""Post hoc controls only. Use three training fields, never the scored field. No closed-loop changes."""
from shared import *
import pandas as pd
def main():
    validate()
    g=pd.read_csv(D/'cues.csv')
    result=[]
    for (mag,field),test in g.groupby(['mag','field']):
        for axis,h in test.groupby('axis'):
            r=g[(g.mag==mag)&(g.field!=field)&(g.axis==axis)]
            sign=1 if r.correct.mean()>=.5 else -1
            q=-h.sign.to_numpy()
            X=h[['v0','v1']].to_numpy()
            def res(t):
                w=(t[['v0','v1']].to_numpy()*(-t.sign.to_numpy()[:,None])).mean(0)
                return compare((X@w)*q,0).mean()
            alt=g[(g.mag!=mag)&(g.field!=field)&(g.axis==axis)]
            assert len(alt)==len(r)==48 and len(h)==16
            result.append(dict(mag=mag,field=field,axis=axis,train_accuracy=r.correct.mean(),polarity=sign,
                original=h.correct.mean(),axis_sign=compare(sign*h.mapped.to_numpy()*q,0).mean(),
                train_other_mag=res(alt),calibrated=res(r)))
    df=pd.DataFrame(result)
    df.to_csv(D/'axis_check.csv',index=False)
    print(df.groupby(['mag','axis'])[['polarity','original','axis_sign','train_other_mag','calibrated']].mean())
    print(df.groupby('mag')[['original','axis_sign','train_other_mag','calibrated']].mean().to_string())
    compare_to=pd.read_csv(D/'cue_summary.csv').set_index(['mag','field'])
    assert np.allclose(df.groupby(['mag','field']).calibrated.mean(),compare_to.loo)
    u=pd.read_csv(D/'rotation.csv')
    assert not u[(u.amplitude==1)&(u.phi==90)].side_higher.any()
    a=pd.read_csv(D/'transfer.csv')
    r=a[(a.amp==1)&(a.pred.abs()>.3)]
    y=a[(a.amp==.5)&(a.cos>.99)&(a.A>0)]
    null=a[(a.amp==1)&(a.cos.abs()<1e-8)]
    print('8bit matches',sum(r.pred*r.rho>0),len(r),'null maxima',null.peak_ratio.max(),'peak discrepancy',abs(y.expected_wp-y.wp).max())
if __name__=='__main__':main()

