"""Held-out run, once. Usage: python -E -B run.py   (needs ZHANG118, VASUDEVAN118 and the GPU; writes rows.json)"""
import json,hashlib
import ens118 as E
here=E.HERE;lock=json.loads((here/'protocol.lock.json').read_text())
for f,h in lock['files'].items():assert hashlib.sha256((here/f).read_bytes()).hexdigest()==h,f+' changed after the lock'
assert not (here/'rows.json').exists(),'the held-out run was already made'
ms=E.load(here/'weights-synthetic.pt');out={}
old=json.loads((E.ROOT/'ranking-118'/'rows.json').read_text())
for cohort,get,blocks in(('zhang',E.R.frames(),[(b,None) for b in range(3,20)]),('vasudevan',E.R.stack(),[(0,0)])):
    rows=[];infos=[];sites=[]
    for b,first in blocks:
        try:r,i,s=E.block_rows(get,b,ms,first)
        except Exception as e:r,i,s=[],dict(block=b,scored=False,reason='truth failed: '+type(e).__name__),[]
        rows+=r;infos.append(i);sites+=s;print(cohort,i,flush=True)
    # the population is that of ranking-118, row for row
    o=old[cohort]['rows'];assert len(o)==len(rows) and all(a['state']==b['state'] and a.get('i')==b.get('i') and a.get('j')==b.get('j') and abs(a.get('evidence',0)-b.get('evidence',0))<1e-9 for a,b in zip(o,rows)),cohort+': rows differ from ranking-118'
    out[cohort]=dict(blocks=infos,rows=rows,sites=sites)
(here/'rows.json').write_text(json.dumps(out))
