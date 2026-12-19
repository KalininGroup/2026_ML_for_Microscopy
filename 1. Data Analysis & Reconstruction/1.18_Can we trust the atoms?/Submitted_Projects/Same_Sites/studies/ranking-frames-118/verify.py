"""Offline check: the lock still matches, and results.json rebuilds from rows.json. Usage: python -E -B verify.py"""
import json,hashlib,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent;lock=json.loads((here/'protocol.lock.json').read_text());bad=[f for f,h in lock['files'].items() if hashlib.sha256((here/f).read_bytes()).hexdigest()!=h]
assert not bad,'changed after the lock: '+', '.join(bad)
out=json.loads((here/'outputs.sha256.json').read_text())
for f,h in out.items():assert hashlib.sha256((here/f).read_bytes()).hexdigest()==h,f
before=(here/'results.json').read_bytes();subprocess.run([sys.executable,'-E','-B',str(here/'analyze.py')],check=True,stdout=subprocess.DEVNULL,cwd=here)
assert (here/'results.json').read_bytes()==before,'results.json did not rebuild byte for byte'
v=json.loads(before)['verdict'];assert v==dict(evidence_vs_confidence='met',evidence_vs_margin='met',ranks_precision=True),v
print('ranking-frames-118: lock intact, %d locked files, results rebuilt byte for byte from rows.json'%len(lock['files']))
