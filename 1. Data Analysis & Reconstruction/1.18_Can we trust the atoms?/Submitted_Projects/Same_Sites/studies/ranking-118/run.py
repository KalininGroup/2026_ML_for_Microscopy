"""Held-out run. Usage: python -E -B run.py   (needs ZHANG118 and VASUDEVAN118; writes rows.json)"""
import json,hashlib
from pathlib import Path
import rank118 as K
here=Path(__file__).resolve().parent;lock=json.loads((here/'protocol.lock.json').read_text())
for f,h in lock['files'].items():assert hashlib.sha256((here/f).read_bytes()).hexdigest()==h,f+' changed after the lock'
out={}
for cohort,get,blocks in(('zhang',K.R.frames(),[(b,None) for b in range(3,20)]),('vasudevan',K.R.stack(),[(0,0)])):
    rows=[];infos=[]
    for b,first in blocks:
        try:r,i=K.block_rows(get,b,first)
        except Exception as e:r,i=[],dict(block=b,scored=False,reason='truth failed: '+type(e).__name__)
        rows+=r;infos.append(i);print(cohort,i,flush=True)
    out[cohort]=dict(blocks=infos,rows=rows)
(here/'rows.json').write_text(json.dumps(out))
