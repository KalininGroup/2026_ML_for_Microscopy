"""Display decision curves for the already locked two-field transfer experiment."""
from pathlib import Path
import numpy as np
import json

def assemble(doc,folder):
    def read(name):return json.loads((folder/name).read_text())
    plan=read('design.json')
    ref=read('summary.json')['all']['native']
    assert plan['arms']==['LMF','HF2'] and plan['classifiers']==['frozen','mixed','only']
    with np.load(folder/'scores.npz',allow_pickle=False)as data:
        keep=data['render']==0
        scores=data['score'][keep,...,0]
        labels=np.array(plan['labels'])[data['origin'][keep]]
    assert scores.shape==(1056,2,3,8) and np.isfinite(scores).all()
    family=labels[:,1]*100+labels[:,2]
    keys=np.unique(family)
    assert np.array_equal(keys,ref['families'])
    thresholds=np.arange(-60,61)/10
    out={}
    for j,key in enumerate(plan['arms']):
        view=out[key]={}
        for ib,bg in enumerate(('stable','epsilon','hopping','both')):
            grid=view[bg]={}
            for c,classifier in enumerate(plan['classifiers']):
                x=scores[:,j,c,2*ib:2*ib+2]
                rate=np.mean([(x[family==g,:,None]>thresholds).mean(0) for g in keys],axis=0)
                row=ref[key][classifier]['by_background'][bg]
                assert np.allclose(rate[:,60],[row['zero_cut']['fpr'],row['zero_cut']['tpr']],atol=1.e-12,rtol=0.)
                assert (rate[:,0]==1).all() and (rate[:,-1]==0).all() and (np.diff(rate,axis=1)<=0).all()
                grid[classifier]=dict(auc=round(row['auc'],7),rates=np.rint(rate*100000).astype(int).tolist())
    encoded=json.dumps(out,separators=(',',':'),allow_nan=False)
    here=Path(__file__).parent
    for ext in ('html','css','js'):
        marker='%%ALERT'+ext.upper()+'%%'
        assert doc.count(marker)==1
        doc=doc.replace(marker,(here/('alerts.'+ext)).read_text())
    assert doc.count('%%CURVES%%')==1
    return doc.replace('%%CURVES%%',encoded)
