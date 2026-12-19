"""Single-image dark fissure segmentation. No DIC or reference inputs."""
from pathlib import Path
import cv2 as cv
import torch
from torch import nn
import numpy as np

WEIGHTS=Path(__file__).resolve().parents[1]/'data'/'visual_v2.npz'


def features(a):
    x=a.astype('f')/255
    mean=cv.blur(x,(41,41))
    sd=np.sqrt(np.maximum(cv.blur(x*x,(41,41))-mean*mean,0)+.0025)
    z=(mean-x)/sd
    sample=lambda v:v[::2,::2]
    base=sample(cv.blur(z,(3,3)))
    return np.stack([sample(x),sample(z),sample(cv.dilate(z,None)),sample(cv.erode(z,None)),base,
        sample(cv.blur(z,(9,9))),sample(cv.blur(z,(19,19))),
        sample((cv.erode(x,np.ones((25,25),'u1'))-x)/sd)],axis=-1).clip(-5,5)

def network():
    layers=[]
    for d in (1,1,2,4,2,1):
        layers.extend([nn.Conv2d(8,8,3,padding=d,dilation=d),nn.ReLU()])
    return nn.Sequential(*layers,nn.Conv2d(8,1,1)).to(memory_format=torch.channels_last)

class Visual:
    def __init__(self):
        self.model=network().eval()
        with np.load(WEIGHTS,allow_pickle=False) as data:
            self.model.load_state_dict({k:torch.from_numpy(data[k]) for k in self.model.state_dict()})
            self.cut=float(data['cut'])

    @torch.inference_mode()
    def predict(self,image):
        # Even tile origins preserve the two-pixel sampling phase.
        h,w=image.shape
        result=np.empty(((h+1)//2,(w+1)//2),'f')
        for y in range(0,h,1024):
            for x in range(0,w,1024):
                t,l=max(y-48,0),max(x-48,0)
                patch=image[t:y+1072,l:x+1072]
                z=torch.from_numpy(features(patch)).permute(2,0,1)[None]
                tile=self.model(z).sigmoid()[0,0].numpy()
                a,b=(y-t)//2,(x-l)//2
                result[y//2:y//2+512,x//2:x//2+512]=tile[a:a+512,b:b+512]
        return result

    def segment(self,score):
        # Reject isolated dark flecks on the 2 px lattice.
        _,labels,stats,_=cv.connectedComponentsWithStats((score>=self.cut).astype('u1'))
        keep=(stats[:,4]>=12)&(stats[:,2:4].max(1)>=10)
        keep[0]=False
        return keep[labels]

    def measure(self,cur,inside,local,f,blocked):
        from time import perf_counter
        start=perf_counter()
        score=self.predict(cur)
        support=cv.erode(inside[::2,::2].astype('u1'),np.ones((17,17),'u1'),borderType=cv.BORDER_CONSTANT,borderValue=0)
        score[support==0]=0
        mask=self.segment(score)
        # Match image evidence to displaced material, allowing for a gap between faces.
        dst=np.nan_to_num(local*.5,nan=-100.).astype('f')
        def project(z):
            return cv.remap(cv.dilate(z,cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11))),dst,None,cv.INTER_NEAREST)
        projected=project(score)
        projected[~f['valid']]=np.nan
        sites=(project(mask.astype('u1'))!=0)&f['valid']
        both=sites&f['candidate']&bool(not blocked)
        f.update(visual_score=projected,visual_sites=sites,visual_both=both,
                 visual_packed=np.packbits(mask,axis=1))
        return dict(image_sites=int(sites.sum()),agreement_sites=int(both.sum()),
                    image_ms=round(1000*(perf_counter()-start),2))
