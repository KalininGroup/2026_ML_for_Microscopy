"""Post hoc. Scores the rule the tool actually ships: a fixed threshold on the repaired score, per changed spacing.
Compared with always falling back to raw and never falling back. Usage: python -E -B shipped.py"""
import json,runpy,io,contextlib
from pathlib import Path
import numpy as np
import tool118
here=Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):E=runpy.run_path(str(here/'evaluate.py'))
m=tool118.model();out={'threshold':m['threshold']}
print('%-14s %9s %7s | %9s %7s %6s | %7s %7s %6s | %s'%('cohort','changed','real','flagged','real','prec.','reject','real','lost%','always flag: precision'))
for ds in('synthetic','wei','experimental','bfo','blur'):
    c=E['syn'] if ds=='synthetic' else E['cohort'](ds);s=tool118.score(c['X'],m);f=s>=m['threshold'];r=c['real']
    row=dict(changed=int(len(r)),real=int(r.sum()),flagged=int(f.sum()),flagged_real=int((f&r).sum()),rejected=int((~f).sum()),rejected_real=int((~f&r).sum()))
    row['precision']=row['flagged_real']/max(1,row['flagged']);row['real_lost_by_reject']=row['rejected_real']/max(1,row['real']);row['always_flag_precision']=row['real']/max(1,row['changed']);out[ds]=row
    print('%-14s %9d %7d | %9d %7d %6.3f | %7d %7d %6.1f | %.3f'%(ds,row['changed'],row['real'],row['flagged'],row['flagged_real'],row['precision'],row['rejected'],row['rejected_real'],100*row['real_lost_by_reject'],row['always_flag_precision']))
# each single signal flagging the same number of spacings per cohort (fair sign from posthoc.json)
P=json.loads((here/'posthoc.json').read_text())['synthetic'];col=E['col']
print('\nreal spacings kept when each ranking flags the same number as the tool')
for ds in('synthetic','wei'):
    c=E['syn'] if ds=='synthetic' else E['cohort'](ds);n=out[ds]['flagged'];r=c['real'];line={'tool':out[ds]['flagged_real']}
    for name,k in col.items():
        s=P[name]['sign']*np.clip(c['X'][:,k],-.25,1.75) if k==1 else P[name]['sign']*c['X'][:,k];order=np.lexsort((np.random.default_rng(118).permutation(len(s)),-s));line[name]=int(r[order[:n]].sum())
    out[ds]['same_count_real']=line;print('  %-10s of %d real: '%(ds,out[ds]['real'])+', '.join('%s %d'%kv for kv in line.items()))
(here/'shipped.json').write_text(json.dumps(out,indent=1))
