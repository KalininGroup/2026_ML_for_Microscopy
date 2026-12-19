"""Offline check: hashes, then every JSON and CSV behind the figures reproduced byte for byte. No abTEM needed.
Usage: python -E -B verify.py"""
import json,hashlib,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent;H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for lock in('protocol.lock.json','renders.sha256.json'):
    L=json.loads((here/lock).read_text());L=L.get('sha256',L)
    for n,h in L.items():assert H(here/n)==h,n
print('protocol and render hashes match')
names=['frames.json','per_image.csv','nesting.json','warnings.json','simulation.json'];before={n:H(here/n) for n in names}
for s in('frames.py','sim.py'):
    r=subprocess.run([sys.executable,'-E','-B',s],cwd=here,capture_output=True,text=True);assert r.returncode==0,r.stderr[-800:]
for n in names:assert H(here/n)==before[n],n
print('frames.json, per_image.csv, nesting.json, warnings.json and simulation.json reproduced byte for byte')
F=json.loads((here/'frames.json').read_text());N=json.loads((here/'nesting.json').read_text());W=json.loads((here/'warnings.json').read_text());S=json.loads((here/'simulation.json').read_text())
P=F['pooled'];assert [P[a]['measurable'] for a in('raw','starter pipeline','filtered first')]==[482,455,474] and F['shared_three_arm']==450 and sum(F['returned_per_frame'])==19
assert N['experimental']['images_starter_subset']==10 and N['synthetic']['images_starter_subset']==4848
assert W['synthetic']['caught']+W['synthetic']['missed']==W['synthetic']['failures'] and W['experimental']['cleared']==0
assert S['render']['reproduction_max_abs_diff']<1e-6 and S['min_sites_of_16']==16
print('archived counts 482, 455, 450 hold; 19 spacings return; starter detections are a subset of filtered-first in all 10 frames and all 4,848 synthetic images')
print('whole-column control within 0.05 of 1:',{k:all(v) for k,v in S['control_joint_within_0p05'].items()})
r=subprocess.run([sys.executable,'-E','-B','figures.py'],cwd=here,capture_output=True,text=True);assert r.returncode==0,r.stderr[-800:];print(r.stdout.strip())
