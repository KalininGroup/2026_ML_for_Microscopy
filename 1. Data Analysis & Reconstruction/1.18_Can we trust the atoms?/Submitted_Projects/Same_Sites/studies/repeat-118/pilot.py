"""Pilot on Zhang blocks 1 and 2 only (frames 25 to 74). Fixes every threshold used later. Usage: python -E -B pilot.py"""
import json,numpy as np
from pathlib import Path
import repeat118 as R
here=Path(__file__).resolve().parent;get=R.frames();S=3.0;names=('evidence','tool','margin','confidence','length');rows=[];blocks={}
for b in(1,2):
    C=R.consensus(get,b);rb=[]
    for k in C['test']:rb+=R.score_frame(C['imgs'][k],C['shifts'][k],C,S)[0]
    use=[r for r in rb if not r['excluded']];real=np.array([r['real'] for r in use]);rows+=use
    blocks[b]=dict(reference_frames=len(C['ref']),test_frames=len(C['test']),dropped=C['dropped'],nodes=C['nodes'],confirmed=len(C['cols']),candidates=len(rb),excluded=len(rb)-len(use),real=int(real.sum()),share_real=round(float(real.mean()),4),
        auc={n:round(R.auc([r[n] for r in use],real),4) for n in names+('agreement','returns')})
real=np.array([r['real'] for r in rows]);thr={n:float(np.quantile(np.array([r[n] for r in rows])[real],.01)) for n in names}
out=dict(width_px=S,blocks=blocks,pooled=dict(candidates=len(rows),real=int(real.sum())),thresholds=thr,rule='threshold = 1st percentile of the score among real pilot spacings; a spacing is kept when its score is at or above it',
    cleared_at_threshold={n:round(float(((np.array([r[n] for r in rows])<thr[n])&~real).sum()/(~real).sum()),4) for n in names})
(here/'pilot.json').write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
