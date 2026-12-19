"""Offline check: hashes, detections reproduced for the ten frames, results reproduced byte for byte. Usage: python -E -B verify.py"""
import json,hashlib,subprocess,sys
from pathlib import Path
import numpy as np
import detect
here=Path(__file__).resolve().parent;H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for f,d in(('protocol.lock.json',here),('detections.sha256.json',here/'detections')):
    L=json.loads((here/f).read_text());L=L.get('sha256',L)
    for n,h in L.items():assert H(d/n)==h,n
print('protocol and detection hashes match')
im=detect.rd(detect.inp/'experimental'/'images.npz');sv=detect.rd(here/'detections'/'experimental.npz')
for i,shape in enumerate(im['shape']):
    x=im['values'][im['cut'][i]:im['cut'][i+1]].reshape(shape).astype(float)
    for a in detect.ARMS:assert np.array_equal(detect.run(x,a)[0],sv[a][sv[a+'_cut'][i]:sv[a+'_cut'][i+1]]),(i,a)
print('detections for all five arms reproduced on the ten frames')
assert detect.run(np.full((32,32),np.nan),'median')[0].shape==(0,3) and detect.run(np.full((32,32),np.nan),'wiener')[1]   # non-finite input: zero detections, reason recorded, no crash
b=H(here/'results.json');r=subprocess.run([sys.executable,'-E','-B','score.py'],cwd=here,capture_output=True,text=True);assert r.returncode==0,r.stderr[-600:];assert H(here/'results.json')==b
print('results.json reproduced byte for byte; archived counts check passed inside score.py')
b=H(here/'posthoc.json');r=subprocess.run([sys.executable,'-E','-B','posthoc.py'],cwd=here,capture_output=True,text=True);assert r.returncode==0,r.stderr[-600:];assert H(here/'posthoc.json')==b
P=json.loads((here/'posthoc.json').read_text());assert P['ten_frames']==dict(lost_archived=32,of_those_measurable_filtered_first=19,lost_filtered_first=13,of_those_also_lost_archived=13) and list(P['groups'].values())==[404,10,64]
print('posthoc.json reproduced; 19 of the 32 lost spacings are measurable when filtering first')
R=json.loads((here/'results.json').read_text());print('archive check:',R['archive_check'])
for k in('median vs gauss_first','wiener vs gauss_first'):print(k,'rule met:',R['synthetic (primary)']['compare'][k]['rule_met'])
