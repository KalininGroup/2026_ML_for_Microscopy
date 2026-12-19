"""Offline check. NumPy and SciPy, no image data needed. Usage: python -E -B verify.py"""
import json,hashlib,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lock=json.loads((here/'protocol.lock.json').read_text())
for f,h in lock['files'].items():assert sha(here/f)==h,f+' differs from the protocol lock'
assert sha(here.parent/'protocol.lock.json')==lock['parent_lock'],'parent lock changed'
for f,h in json.loads((here.parent/'protocol.lock.json').read_text())['files'].items():assert sha(here.parent/f)==h,f+' differs from the parent lock'
A=json.loads((here/'results.json').read_text())['a_zhang'];assert sum(b['scored'] for b in json.loads((here/'blocks.json').read_text()) if b['cohort']=='zhang')>=10 and A['cutoff_loss']>=200,'experiment A gate'
for f,h in json.loads((here/'outputs.sha256.json').read_text()).items():assert sha(here/f)==h,f+' differs from the recorded output'
before=(here/'results.json').read_bytes();subprocess.run([sys.executable,'-E','-B',str(here/'stress.py'),'analyze'],check=True,capture_output=True,cwd=here)
a=(here/'results.json').read_bytes();(here/'results.json').write_bytes(before);assert a.replace(b'\r\n',b'\n')==before.replace(b'\r\n',b'\n'),'results.json is not reproduced (line endings aside); the stored file was put back'
r=json.loads(before);a=r['a_zhang'];print('lock holds, locked',lock['locked'])
print('A1 return rule: %d of %d real (%.1f%%), passes: %s'%(a['returns']['real'],a['returns']['n'],100*a['returns']['share_real'],a['a1_returns_passes']))
e=a['rules']['evidence'];print('A2 evidence on cutoff losses: kept %.1f%%, cleared %.1f%%, passes: %s'%(100*e['share_real_kept'],100*e['share_spurious_cleared'],a['a2_evidence_passes']))
print('B radius 1.5 and 3 px meet the bar:',r['b_zhang']['1.5']['meets_bar'],r['b_zhang']['3.0']['meets_bar'])
