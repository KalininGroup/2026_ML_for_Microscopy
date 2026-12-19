import json,sys
from pathlib import Path
for n in sys.argv[1:]:
 p=Path('experiments/raw/'+n+'.json')
 if not p.exists():continue
 j=json.loads(p.read_text())
 for e in j['events']:
    if e['task']!='eucentric_height':continue
    r=next(r for r in j['official']['tasks'][e['task']]['runs'] if r['seed']==e['seed'])
    print(n,e['seed'],round(r['start_um'],4),round(r['end_um'],4),e['acquisitions'],e['moves'],r['error'])
    for q in e['pairs']:print('  ',*[round(float(z),4) for z in [q['sine_span'],q['px_nm'],*q['shift_rc'],q['confidence'],q.get('proposal_nm',0)]])
