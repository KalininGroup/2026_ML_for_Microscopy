"""Offline check for the thermal study. NumPy and SciPy only, no abTEM.
Confirms the saved files match final.lock.json, then recomputes every result from the saved planes and
checks results.json, extra.json, calibration.json and both static gain files reproduce byte for byte.
Usage: python -E -B verify.py"""
import json,hashlib,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent;H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock=json.loads((here/'final.lock.json').read_text())['sha256']
for n,h in lock.items():assert H(here/n)==h,n
print('%d files match final.lock.json'%len(lock))
for name,f in(('pre-registration','preregistration.lock.json'),('amendment 1','amendment-1.lock.json'),('amendment 2','amendment-2.lock.json')):
    L=json.loads((here/f).read_text());L=L.get('sha256',L);bad=[n for n,h in L.items() if isinstance(h,str) and len(h)==64 and (here/n).exists() and H(here/n)!=h]
    print('%s lock: changed since that lock: %s'%(name,bad or 'none'))
outs=['results.json','extra.json','calibration.json','static/gains.json','static-gpu/gains.json'];before={n:H(here/n) for n in outs}
for cmd in(['analyze118.py','static','static'],['analyze118.py','static','static-gpu'],['extra118.py'],['calibrate118.py']):   # extra118 runs gates118 on import
    r=subprocess.run([sys.executable,'-E','-B',*cmd],cwd=here,capture_output=True,text=True);assert r.returncode==0,(cmd,r.stderr[-800:])
assert before=={n:H(here/n) for n in outs},'a result changed on recomputation'
print('results, sensitivity, calibration and static gains reproduced byte for byte from the saved planes')
R=json.loads((here/'results.json').read_text());g=R['gains']['Ti10']
print('thermal Ti-only 10 pm gain by thickness:',[round(x,3) for x in g['mean']]);print('largest upper interval end: %.3f'%max(g['hi']));print('T2 holds:',R['T2'],'| T3:',sorted(set(R['T3'])),'| T4 holds:',R['T4_holds'])
