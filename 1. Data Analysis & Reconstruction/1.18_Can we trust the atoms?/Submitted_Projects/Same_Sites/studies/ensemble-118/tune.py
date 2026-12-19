"""Development blocks only: the ensemble detector over a grid of cutoff and member vote.
Usage: python -E -B tune.py   (needs ZHANG118 and the GPU). Writes tune.json."""
import json
import numpy as np
import ens118 as E
ms=E.load(E.HERE/'weights-synthetic.pt');get=E.R.frames();G=[(c,v) for c in(.25,.5,.7,1.) for v in(0.,.1,.2,.3,.4,.5,.7,.9,1.1)];tot={}
for b in(1,2):
    C=E.R.consensus(get,b)
    for k in C['test']:
        img=C['imgs'][k];maps=np.stack([E.norm(D) for D in E.apply(ms,img)])
        for z,c in G:
            t=E.site_table(E.arms(img,maps,z,c),C['shifts'][k],C)
            for a in(('raw','starter','ensemble') if (z,c)==G[0] else ('ensemble',)):
                key=a if a!='ensemble' else 'ensemble cut=%g vote=%g'%(z,c);d=tot.setdefault(key,{})
                for q,v in t[a].items():d[q]=d.get(q,0)+v
for k,t in tot.items():print('%-24s found %.1f%% spurious %4d position %.3f px spacings %.1f%% spacing error %.3f px'%(k,100*t['found']/t['columns'],t['spurious'],t['position_error_sum']/t['found'],100*t['pairs_measured']/t['pairs'],t['spacing_error_sum']/t['pairs_measured']))
(E.HERE/'tune.json').write_text(json.dumps(tot,indent=1))
