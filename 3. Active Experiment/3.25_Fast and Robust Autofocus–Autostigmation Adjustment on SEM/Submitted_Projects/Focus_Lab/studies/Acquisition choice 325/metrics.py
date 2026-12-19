import pandas as pd,numpy as np
from acquisition_core import D
def contrasts(df,arm,comparators):
    keys=['field','site','start']
    t=df.pivot(index=keys,columns='policy',values='exact')
    result=[]
    for b in comparators:
        diff=t[arm]-t[b]
        by=diff.groupby(level=0).mean()
        omits=[by.drop(i).mean()for i in by.index]
        result.append(dict(policy=arm,control=b,wins=int((diff>0).sum()),losses=int((diff<0).sum()),net=by.mean(),positive=int((by>0).sum()),negative=int((by<0).sum()),omit_min=min(omits),omit_max=max(omits)))
    return result
def opportunities(df,selector):
    wide=df.pivot(index=['field','site','start'],columns='policy',values='exact')
    a=wide.gain_plain
    b=wide.zoom_plain
    q=df[df.policy==selector].set_index(['field','site','start']).sort_index()
    choose=(q.arm=='gain_plain')
    assert set(q.arm)<=set(['gain_plain','zoom_plain']) and np.array_equal(q.exact,np.where(choose,a,b))
    # Exact expected success if the same number of decisions was allocated uniformly.
    expect_global=choose.mean()*a.mean()+(1-choose.mean())*b.mean()
    expect_field=(b+choose.groupby(level=[0,1]).transform('mean')*(a-b)).mean()
    return dict(policy=selector,gain_choices=int(choose.sum()),win_only_gain=int((a>b).sum()),win_only_zoom=int((b>a).sum()),chosen=int(q.exact.sum()),oracle=int(np.maximum(a,b).sum()),expected_global=expect_global,expected_site=expect_field)

