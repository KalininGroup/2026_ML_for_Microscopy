"""Per-block view of the held-out result, from rows.json. Written after the registered run; no rule. Usage: python -E -B perblock.py"""
import json,collections,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent;s=importlib.util.spec_from_file_location('ensemble118_analyze',here/'analyze.py');A=importlib.util.module_from_spec(s);s.loader.exec_module(A)
d=json.loads((here/'rows.json').read_text())['zhang'];by=collections.defaultdict(list)
for x in d['sites']:by[x['block']].append(x)
out=[]
for b in sorted(by):
    t=A.site_sums(by[b]);z=A.cohort(dict(blocks=[dict(block=b,scored=True)],rows=[r for r in d['rows'] if r.get('block')==b],sites=by[b]),False)
    out.append(dict(block=b,pairs_points=t['ensemble']['pairs_percent']-t['starter']['pairs_percent'],spacing_error_px=t['ensemble']['spacing_error_px']-t['starter']['spacing_error_px'],
                    spurious=t['ensemble']['spurious']-t['starter']['spurious'],aurc_combined=z['all']['scores']['combined']['aurc'],aurc_evidence=z['all']['scores']['evidence']['aurc']))
n=len(out);summary=dict(blocks=n,more_spacings=sum(o['pairs_points']>0 for o in out),lower_error=sum(o['spacing_error_px']<0 for o in out),fewer_spurious=sum(o['spurious']<0 for o in out),
                        equal_spurious=sum(o['spurious']==0 for o in out),combined_below_evidence=sum(o['aurc_combined']<o['aurc_evidence'] for o in out))
(here/'perblock.json').write_text(json.dumps(dict(summary=summary,blocks=out),indent=1));print(summary)
