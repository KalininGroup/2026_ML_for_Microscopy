"""Usage: python -E -B run.py   Checks the lock and the archived counts, then writes rows.json. Scored once."""
import json,hashlib
from pathlib import Path
import ten118 as M
here=Path(__file__).resolve().parent;lock=json.loads((here/'protocol.lock.json').read_text())
for f,h in lock['files'].items():assert hashlib.sha256((here/f).read_bytes()).hexdigest()==h,f+' changed after the lock'
F=M.load();c=M.selftest(F);print('self-test',c)
assert c==dict(reference=514,raw=482,smoothed=455,extra_raw=56,extra_smoothed=51),'archived counts not reproduced'
rows=[];infos=[]
for k,(img,xy) in enumerate(F,1):
    r,i=M.frame_rows(img,xy);rows+=[dict(x,block=k) for x in r];infos.append(dict(frame=k,**i));print(infos[-1],len(r),flush=True)
(here/'rows.json').write_text(json.dumps(dict(selftest=c,frames=infos,rows=rows)))
