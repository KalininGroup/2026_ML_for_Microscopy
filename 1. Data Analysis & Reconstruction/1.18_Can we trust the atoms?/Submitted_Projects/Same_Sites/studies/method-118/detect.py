"""Detections of the five arms on the new images. Opens no reference. Usage: python -E -B detect.py"""
import json,hashlib
from pathlib import Path
import numpy as np
import common as C
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for n,h in json.loads((C.here/'protocol.lock.json').read_text())['files'].items():assert H(C.here/n)==h,n
P=json.loads((C.here/'prepared.json').read_text());assert H(C.DATA/'images.npy')==P['images_npy_sha256']
tuned=json.loads((C.here/'pilot.json').read_text())['tuned_cutoff'];im=np.load(C.DATA/'images.npy');res={a:[] for a in C.ARMS};teq=[];fail=[]
for i,x in enumerate(im):
    d,t,f=C.arms(x.astype(float),tuned);teq.append(t);fail+=[(i,)+e for e in f]
    for a in C.ARMS:res[a].append(d[a])
    if i%1000==999:print(i+1,flush=True)
save={'t_eq':np.array(teq)}
for a in C.ARMS:save[a],save[a+'_cut']=C.pack(res[a])
np.savez_compressed(C.here/'detections.npz',**save);(C.here/'failures.json').write_text(json.dumps(fail,indent=1))
(C.here/'detections.sha256.json').write_text(json.dumps({n:H(C.here/n) for n in('detections.npz','failures.json')},indent=1));print({a:len(save[a]) for a in C.ARMS},'failures',len(fail))
