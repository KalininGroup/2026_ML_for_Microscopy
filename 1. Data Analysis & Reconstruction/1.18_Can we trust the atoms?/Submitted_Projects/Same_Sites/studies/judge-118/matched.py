"""Matched retention, run after the sealed test, no rule. The judge's radius was set where it kept 97.1% of the real cutoff losses of the pilot;
the three scores of score-118 were held at thresholds that kept about 99%. Here each score is given the threshold that keeps the same 97.1%
of the pilot's real cutoff losses, and is then applied to the sealed blocks.
Usage: python -E -B matched.py   NumPy only. Writes matched.json."""
import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;root=here.parent
P=[r for r in json.loads((root/'score-118'/'pilot_rows.json').read_text()) if r['cutoff_loss']]
A=[r for r in json.loads((root/'score-118'/'rows_a.json').read_text())['rows'] if r['cutoff_loss'] and r['cohort']=='zhang']
J=[r for r in json.loads((here/'pilot_rows.json').read_text()) if r['cutoff_loss']];target=float(np.mean([r['wide']<=2.25 for r in J if r['real']]))
out=dict(note='run after the sealed test; no rule',pilot_share_kept_by_judge=round(target,4),scores={})
for n in('evidence','combined','anyof'):
    v=np.sort([r[n] for r in P if r['real']]);k=int(round((1-target)*len(v)));thr=float(v[k])     # the k lowest real pilot losses are given up, as many as the judge gave up
    def part(D):
        real=np.array([r['real'] for r in D],bool);keep=np.array([r[n] for r in D])>=thr
        return dict(real=int(real.sum()),spurious=int((~real).sum()),kept_real=int((keep&real).sum()),cleared_spurious=int((~keep&~real).sum()),share_real_kept=round(float(keep[real].mean()),4),share_spurious_cleared=round(float((~keep[~real]).mean()),4))
    out['scores'][n]=dict(threshold=thr,pilot=part(P),sealed=part(A))
(here/'matched.json').write_text(json.dumps(out,indent=1))
print('judge kept',out['pilot_share_kept_by_judge'],'of real pilot losses')
for n,q in out['scores'].items():print('%-9s pilot kept %.1f%% cleared %.1f%% | sealed kept %d (%.1f%%) cleared %d (%.1f%%)'%(n,100*q['pilot']['share_real_kept'],100*q['pilot']['share_spurious_cleared'],q['sealed']['kept_real'],100*q['sealed']['share_real_kept'],q['sealed']['cleared_spurious'],100*q['sealed']['share_spurious_cleared']))
