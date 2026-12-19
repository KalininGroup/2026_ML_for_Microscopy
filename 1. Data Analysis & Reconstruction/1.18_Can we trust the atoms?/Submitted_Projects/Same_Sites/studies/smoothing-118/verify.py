"""Offline check. Usage: python -E -B verify.py"""
import json,hashlib,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent;H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
L=json.loads((here/'protocol.lock.json').read_text());assert H(here/'PROTOCOL.md')==L['sha256']['PROTOCOL.md'];print('protocol hash matches')
b=H(here/'results.json');r=subprocess.run([sys.executable,'-E','-B','smooth118.py'],cwd=here,capture_output=True,text=True);assert r.returncode==0,r.stderr[-600:];assert H(here/'results.json')==b
print('results.json reproduced byte for byte; unfiltered gains matched the saved thermal study inside smooth118.py')
R=json.loads((here/'results.json').read_text());m=R['thermal']['matched']['Ti10']
assert [m['verdict'][i] for i in(0,1,5)]==['no material change','inconclusive','inconclusive'] and max(m['diff_hi'])<0 and R['controls']['min_sites_of_16']==16
assert all(R['controls']['matched']['joint_within_0p02']) and not any(R['controls']['double']['joint_within_0p02'])
print('matched width, Ti-only difference:',[round(x,3) for x in m['diff']])
for n,d in((482,93.8),(455,88.5),(474,92.2),(471,91.6),(475,92.4)):assert round(100*n/514,1)==d
D=json.loads((here.parent/'denoisers-118'/'results.json').read_text())['experimental (transfer)']['table']
assert [D[a]['measurable'] for a in('raw','gauss_archived','gauss_first','median','wiener')]==[482,455,474,471,475] and [round(D[a]['shared_error_px'],3) for a in('raw','gauss_archived','gauss_first','median','wiener')]==[.372,.222,.222,.268,.382]
print('fractions and agreement figures match denoisers-118/results.json')
