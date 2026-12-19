"""Offline check. NumPy only, no image data needed. Usage: python -E -B verify.py"""
import json,hashlib,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lock=json.loads((here/'protocol.lock.json').read_text())
for f,h in lock['files'].items():assert sha(here/f)==h,f+' differs from the protocol lock'
out=json.loads((here/'outputs.sha256.json').read_text())
for f,h in out.items():assert sha(here/f)==h,f+' differs from the recorded output'
before=(here/'results.json').read_bytes();subprocess.run([sys.executable,'-E','-B',str(here/'analyze.py')],check=True,capture_output=True,cwd=here)
a=(here/'results.json').read_bytes();(here/'results.json').write_bytes(before);assert a.replace(b'\r\n',b'\n')==before.replace(b'\r\n',b'\n'),'results.json is not reproduced (line endings aside); the stored file was put back'
r=json.loads(before);p=r['primary'];print('protocol lock holds for %d files, locked %s'%(len(lock['files']),lock['locked']))
print('Zhang blocks scored: %d of 17; candidates %d, real %d'%(r['zhang_blocks_scored'],r['zhang']['candidates'],r['zhang']['real']))
print('primary: real kept %.1f%% %s, spurious cleared %.1f%% %s, passes: %s'%(100*p['share_real_kept'],p['share_real_kept_ci'],100*p['share_spurious_cleared'],p['share_spurious_cleared_ci'],p['passes']))
print('evidence better than:',{k:v['evidence_better'] for k,v in r['zhang']['against_evidence'].items()})
v=r['vasudevan']['rules']['evidence'];print('Vasudevan: real kept %d/%d, spurious cleared %d/%d'%(v['kept_real'],v['real'],v['cleared_spurious'],v['spurious']))
