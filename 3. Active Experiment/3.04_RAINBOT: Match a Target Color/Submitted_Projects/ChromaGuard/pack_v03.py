"""Package an evaluated candidate only; optional model is packaged beside filter.py."""
import argparse,hashlib,json,zipfile
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('candidate'); p.add_argument('--results',type=Path,default=Path('results_v03.json')); p.add_argument('--out',type=Path); a=p.parse_args()
here=Path(__file__).resolve().parent; src=here/'variants_v03'/(a.candidate+'.py'); model=src.parent/'detector_v03.npz'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=json.loads(a.results.read_text()); valid=[r for r in rows if r.get('candidate')==a.candidate and r.get('status')=='ok' and r.get('filter_sha256')==sha(src) and (not a.candidate.startswith('learned') or r.get('model_sha256')==sha(model))]
if not valid: p.error('No successful result for these exact candidate bytes')
out=a.out or Path('ChromaGuard_'+a.candidate+'_submission.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    z.write(src,'filter.py')
    if a.candidate.startswith('learned'): z.write(model,'detector_v03.npz')
print('Created',out,'bytes:',out.stat().st_size,'sha256:',sha(out))
for r in valid: print(r['mode'],r['seed'],r['score'],r['flags_f1'],r.get('slowest_photo_s'))
