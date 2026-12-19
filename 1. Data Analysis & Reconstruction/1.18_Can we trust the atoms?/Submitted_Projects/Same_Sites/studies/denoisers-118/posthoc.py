"""Post hoc counts for the report, written after scoring. Usage: python -E -B posthoc.py"""
import json,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):import score
out={}
ex=score.ex;r,a,f=ex['M']['raw'],ex['M']['gauss_archived'],ex['M']['gauss_first']
out['ten_frames']=dict(lost_archived=int((r&~a).sum()),of_those_measurable_filtered_first=int((r&~a&f).sum()),lost_filtered_first=int((r&~f).sum()),of_those_also_lost_archived=int((r&~f&~a).sum()))
out['groups']={k:v['compare']['median vs gauss_first']['groups'] for k,v in score.report.items() if k!='archive_check'}
# Wiener: lost spacings with a reference endpoint within 3 px of the image border, synthetic cohort
ds='synthetic';ref=score.rd(score.inp/ds/'reference.npz');im=score.rd(score.inp/ds/'images.npz');c=score.cs['synthetic (primary)'];n=c['n'];k=0;res={a_:[0,0] for a_ in('wiener','gauss_first','median')};allp=[0,0]
for i in range(n):
    xy=ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float);e=score.edges(xy);h,w=im['shape'][i]
    nb=lambda p:(p[:,0]<3)|(p[:,1]<3)|(p[:,0]>w-1-3)|(p[:,1]>h-1-3)
    edge=nb(xy[e[:,0]])|nb(xy[e[:,1]]) if len(e) else np.zeros(0,bool);sl=slice(k,k+len(e));k+=len(e)
    allp[0]+=int(edge.sum());allp[1]+=len(e)
    for a_ in res:
        lost=c['M']['raw'][sl]&~c['M'][a_][sl];res[a_][0]+=int((lost&edge).sum());res[a_][1]+=int(lost.sum())
out['synthetic_border_3px']=dict(all_reference_spacings=dict(near_border=allp[0],total=allp[1]),lost_vs_raw={a_:dict(near_border=v[0],total=v[1]) for a_,v in res.items()})
(here/'posthoc.json').write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
