from pathlib import Path
import numpy as np,sys,json,os,csv
D=Path(__file__).parent
C=D.parent/'Blind calibration 325'
sys.path.insert(0,str(C))
from environment import E,V,loadmodel,setup,frame,run,STUBS,one,P,sha,decode
from calibration import policy
from evaluate import starts as old_starts
from sem_twin import imaging
import cv2
cv2.setNumThreads(1)
def setup_scene(idx):
    t=setup(idx,771+idx,250000)
    assert not t.real_mode and not t.hub and t.real is None
    return t
def reference(idx,mag):
    name=STUBS[idx][0]
    if idx<4:
        return json.loads((V/'sim/3'/f'{name}{mag}.json').read_text())['reference']
    d=json.loads((C/'records'/f'{name}_{mag}.json').read_text())
    return [d[k]for k in ('wd','sx','sy')]
def scan(t,idx,mag,p,seed,n=388):
    wd,x,y=reference(idx,250000)
    z,i,j=p
    t.st.mag=mag
    assert abs(x+6*i)<=100 and abs(y+6*j)<=100 and 0<wd+3e-6*z<.05
    img,info=frame(t,wd+3e-6*z,x+6*i,y+6*j,seed,s=n)
    assert info['stub']==STUBS[idx][0] and img.shape==(n,n) and img.dtype==np.uint8
    return img,info
def save(p,rows):
    with (D/p).open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def lockcheck():
    x=json.loads((D/'lock.json').read_text())
    for name,value in x['digests'].items():
        assert sha(name)==value,name

