"""Post hoc, written after the registered result was seen. Three checks: why candidates were excluded and what the 2 to 3 px band could do to the result,
how many real spacings were dropped by the cutoff and how many by the 1 px link, and whether filtering first ever returns an endpoint here.
Usage: python -E -B posthoc.py   (needs ZHANG118 and VASUDEVAN118; writes posthoc.json)"""
import json,numpy as np
from pathlib import Path
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import repeat118 as R
T=R.T;here=Path(__file__).resolve().parent;P=json.loads((here/'pilot.json').read_text());thr=P['thresholds']['evidence'];S=P['width_px'];out={}
def reasons(raw,shift,C):
    p=raw+shift[::-1];d,_=cKDTree(C['cols']).query(p);m=C['margin'];h,w=C['mean'].shape
    edge=(p<m).any(1)|(p[:,0]>w-1-m)|(p[:,1]>h-1-m);un=cKDTree(C['unconfirmed']).query(p)[0]<=R.NODE+1 if len(C['unconfirmed']) else np.zeros(len(p),bool)
    return edge,un,(d>R.MATCH)&(d<=R.AMBIG)
def cohort(name,get,blocks,first=None):
    c=dict(candidates=0,scored=0,edge=0,unconfirmed=0,band_only=0);band=[];realm=[];ret=dict(candidates=0,either_endpoint_returns=0,both_usable=0)
    for b in blocks:
        C=R.consensus(get,b,first)
        for k in C['test']:
            img=C['imgs'][k];det=T.detect(img);sg=T.signals(det);lk=sg['link'];lab,col=R.label_sites(det['raw'],C['shifts'][k],C);edge,un,bd=reasons(det['raw'],C['shifts'][k],C)
            lo,hi=np.percentile(img,[1,99]);sc=(img-lo)/max(hi-lo,1e-12);ff=T.starter_fast.predict(ndi.gaussian_filter(img,1.),0.,4,T.CUT)['xy'];back=T.links(det['raw'],ff)
            for q,(i,j) in enumerate(sg['e']):
                if sg['length'][q]<=T.LINK or (lk[i]>=0 and lk[j]>=0):continue
                c['candidates']+=1;ret['candidates']+=1;ri=(lk[i]<0 and back[i]>=0) or (lk[j]<0 and back[j]>=0);ret['either_endpoint_returns']+=int(ri);ret['both_usable']+=int((lk[i]>=0 or back[i]>=0) and (lk[j]>=0 or back[j]>=0))
                if edge[i] or edge[j]:c['edge']+=1
                elif un[i] or un[j]:c['unconfirmed']+=1
                elif lab[i]<0 or lab[j]<0:c['band_only']+=1;band.append(R.evidence(sc,det['raw'][i],det['raw'][j],S)>=thr)
                else:
                    c['scored']+=1
                    if lab[i]==1 and lab[j]==1 and col[i]!=col[j]:realm.append(float(sg['X'][q,1]))
    band=np.array(band,bool);realm=np.array(realm);c.update(band_kept_by_evidence=int(band.sum()),band_cleared_by_evidence=int((~band).sum()))
    return dict(exclusions=c,returns=ret,real=dict(n=len(realm),dropped_below_cutoff=int((realm<0).sum()),dropped_above_cutoff=int((realm>=0).sum()),margin_quartiles=np.round(np.quantile(realm,[.25,.5,.75]),3).tolist()))
res=json.loads((here/'results.json').read_text())
for name,get,blocks,first in(('zhang',R.frames(),range(3,20),None),('vasudevan',R.stack(),[0],0)):
    o=cohort(name,get,blocks,first);e=res[name]['rules']['evidence'];x=o['exclusions'];assert x['scored']==res[name]['candidates'],(x['scored'],res[name]['candidates'])
    k,c=x['band_kept_by_evidence'],x['band_cleared_by_evidence']
    o['bounds']=dict(if_band_all_real=dict(share_real_kept=round((e['kept_real']+k)/(e['real']+k+c),4),share_spurious_cleared=e['share_spurious_cleared']),
                     if_band_all_spurious=dict(share_real_kept=e['share_real_kept'],share_spurious_cleared=round((e['cleared_spurious']+c)/(e['spurious']+k+c),4)))
    out[name]=o;print(name,json.dumps(o))
(here/'posthoc.json').write_text(json.dumps(out,indent=1))
