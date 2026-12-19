"""Isolated synthetic renderer; no running EDMORE server, microscope or model API needed."""
from pathlib import Path
import os,json,hashlib,sys,itertools
import numpy as np
from collections import Counter
D=Path(__file__).parent
P=Path(os.environ['PACK325'])
V=D.parent/'Decision 325'
E=Path(os.environ['ED325'])/'payload/sem/sem_twin'
sys.path[:0]=[str(P/'code'),str(V),os.environ['KG_UP']]
from twin import frame,setup,STUBS,cv2
from signals import one
from learn import load
from focus_first import tune_focus,anis
from replay import encode,decode
cv2.setNumThreads(1)
def sha(f):
    with open(f,'rb')as a:return hashlib.file_digest(a,'sha256').hexdigest()
def loadmodel():
    return load('vol_01','date','full',325),np.array(json.loads((P/'code/align.json').read_text())['date']['vol_01'])
class Scene:
    def __init__(self,idx,mag):
        self.idx=idx;self.mag=mag;self.name=STUBS[idx][0]
        self.t=setup(idx,771+idx,mag)
        assert not self.t.real_mode and self.t.real is None and not self.t.hub
        # The evaluator obtains the surface label once. This image is never available to any arm.
        _,ref=frame(self.t,self.t.true_wd(),0,0,29004)
        self.wd=ref['true_wd_m']
        self.sx=-self.t.st.hidden['stig_x'];self.sy=-self.t.st.hidden['stig_y']
        self.cache={};self.evidence={}
    def reset(self,j):
        self.j=j
        self.cache={}
    def get(self,pos,step):
        k=pos,step
        if k not in self.cache:
            z,x,y=pos
            wd=self.wd+3e-6*z;sx=self.sx+6*x;sy=self.sy+6*y
            assert 0<wd<.05 and max(abs(sx),abs(sy))<=100
            seed=91000000+100000*self.idx+10000*int(self.mag==500000)+100*self.j+step
            im,truth=frame(self.t,wd,sx,sy,seed)
            assert truth['stub']==self.name and im.shape==(388,388) and im.dtype==np.uint8
            f=one(im)
            assert np.isfinite(f).all()
            self.cache[k]=f
            self.evidence[self.j,step,*pos]=(seed,truth['defocus_m']*1e6-z*3,hashlib.sha256(im.tobytes()).hexdigest(),f)
        return self.cache[k]
def run(start,get,net,mat,rule,policy,cap=25):
    pos=start;path=[];out={}
    def buy(delta):
        nonlocal pos
        delta=tuple(map(int,delta))
        assert len(delta)==3 and sum(a!=0 for a in delta)==1 and max(map(abs,delta))<=2 and len(path)+1<cap
        path.append(delta)
        pos=tuple(a+b for a,b in zip(pos,delta))
        return get(pos,len(path))
    policy(get(start,0),buy,net,mat.copy(),rule,out,cap)
    return dict(path=encode(path),requests=len(path)+1,travel=sum(sum(map(abs,d)) for d in path),double=sum(max(map(abs,d))==2 for d in path),end=list(pos),exact=int(not any(pos)),err=sum(map(abs,pos)),**out)

