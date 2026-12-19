"""Generate an ordered challenge for the monitor with no real measurements."""
from pathlib import Path
import cv2 as cv
import numpy as np
from motion import coords


def frames():
    rng=np.random.default_rng(41367)
    p=coords((512,512))
    x,y=p.transpose(2,0,1)
    z=cv.GaussianBlur(rng.normal(size=x.shape).astype('f'),(0,0),1.65)
    a=np.clip(127+75*np.tanh(6*z),0,255).astype('u1')
    yield '00_reference',a
    for i,(dx,dy,width,sigma) in enumerate([(7,-5,0,0),(14,-9,0,0),(17,-12,0,3.8),
                  (20,-10,0,0),(21,-8,4,0),(24,-6,7,0),(28,-4,10,0)],1):
        u=x-dx
        v=y-dy
        d=v-257-18*np.sin(u/62)
        src=v-width*.5*np.sign(d)
        if i>=2:
            u=u-.9*np.tanh((src-259)/21)
        b=cv.remap(a,u,src,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
        b[abs(d)<width*.5]=8
        if sigma:
            b=cv.GaussianBlur(b,(0,0),sigma)
        b=(b+rng.normal(0,2,b.shape)).clip(0,255).astype('u1')
        yield f'{i:02d}_frame',b


def generate(folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    for name,z in frames():
        with (folder/(name+'.tif')).open('xb') as f:
            f.write(cv.imencode('.tif',z)[1].tobytes())


if __name__=='__main__':
    generate(Path(__file__).resolve().parents[1]/'data'/'sem_demo')
