from pathlib import Path
import torch
print(torch.cuda.get_device_name(0))
device='cuda'
P=512
import torch
from torch import nn
class TEMNet(nn.Module):
    """PlainConvUNet 2D E4, solo salida a máxima resolución."""
    def __init__(self,widths):
        super().__init__()
        def block(a,b,s):
            return nn.Sequential(nn.Conv2d(a,b,3,s,1),nn.InstanceNorm2d(b,affine=True),nn.LeakyReLU(.01),
                                 nn.Conv2d(b,b,3,1,1),nn.InstanceNorm2d(b,affine=True),nn.LeakyReLU(.01))
        self.enc=nn.ModuleList(block(widths[i-1] if i else 1,b,2 if i else 1) for i,b in enumerate(widths))
        self.up=nn.ModuleList(nn.ConvTranspose2d(widths[i],widths[i-1],2,2) for i in reversed(range(1,len(widths))))
        self.dec=nn.ModuleList(block(2*b,b,1) for b in reversed(widths[:-1]))
        self.head=nn.Conv2d(widths[0],2,1)
    def forward(self,x):
        skips=[]
        for layer in self.enc:
            x=layer(x)
            skips.append(x)
        for up,dec,skip in zip(self.up,self.dec,skips[-2::-1]):
            x=dec(torch.cat([up(x),skip],dim=1))
        return self.head(x)
import numpy as np, random, json, zipfile, shutil, hashlib, csv, time, os, copy
from PIL import Image
import torch.nn.functional as F

import io
@torch.inference_mode()
def predict(x):
    model.eval()
    h,w=x.shape
    def starts(n):return list(range(0,n-P,P//2))+[n-P]
    win=np.maximum(np.outer(np.hanning(P),np.hanning(P)),.03).astype('float32')
    accum=np.zeros_like(x);den=np.zeros_like(x)
    for i in starts(h):
        for j in starts(w):
            sl=np.s_[i:i+P,j:j+P]
            a=torch.from_numpy(x[sl].copy())[None,None].to(device)
            prob=model(a).softmax(1)[0,1].cpu().numpy()
            accum[sl]+=win*prob;den[sl]+=win
    if not np.isfinite(accum).all() or den.min()<=0:raise ValueError('Predicción no válida')
    return accum/den

def metrics(y,prob):
    m=prob>.5;gt=y.astype(bool)
    tp=int((gt&m).sum());fp=int((~gt&m).sum());fn=int((gt&~m).sum())
    return dict(Dice=2*tp/max(1,2*tp+fp+fn),IoU=tp/max(1,tp+fp+fn),
                Precision=tp/(tp+fp) if tp+fp else float('nan'),Recall=tp/max(1,tp+fn),TP=tp,FP=fp,FN=fn)
def table(name,rows):
    with (out/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

import h5py,cv2 as cv
cv.setNumThreads(3)
torch.set_num_threads(3)
import sys
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('experiments/SEM_S4_20261217_204842')
cfg=json.loads((src/'config.json').read_text())
model=TEMNet(cfg['widths'])
model.load_state_dict(torch.load(src/'best.pt',map_location='cpu',weights_only=True))
model.to(device).eval()
out=Path('experiments')/time.strftime('SEM_S5_%Y%m%d_%H%M%S')
out.mkdir()
print('OUTPUT',out)
raw=Path('data/raw/SEM_nxs_files')
def read(i):
    path=raw/f'03_Image_sequence_sorted_Hackathon{i:04d}.nxs'
    with h5py.File(path,'r') as f:x=f['entry1/measurement/event1/image1/image_2d/real'][()]
    assert x.shape==(4068,4638) and x.dtype==np.uint8,path
    return x
with zipfile.ZipFile('E4_0031.zip') as z:
    y=np.array(Image.open(io.BytesIO(z.read('mask.png'))))>0
    assert np.array_equal(read(31),np.array(Image.open(io.BytesIO(z.read('0031.png')))))
def remap(a,p):
    return cv.remap(a,p,None,cv.INTER_LINEAR)
def flow(a,b):
    return cv.calcOpticalFlowFarneback(a,b,None,.5,5,31,5,7,1.5,0)
def links(a,b):
    h,w=a.shape
    xy=np.stack(np.meshgrid(np.arange(w),np.arange(h)),axis=-1).astype('float32')
    f=flow(a,b);r=flow(b,a)
    def one(u,v):
        p=xy+u
        ok=(p[:,:,0]>=0)&(p[:,:,0]<w-1)&(p[:,:,1]>=0)&(p[:,:,1]<h-1)
        return p,ok&(np.linalg.norm(u+remap(v,p),axis=2)<2)
    return one(f,r),one(r,f)
def maps(images):
    p=[]
    for x in images:
        a=x.astype('float32')
        p.append(predict((a-a.mean())/max(a.std(),1e-6)))
    (f,v),r1=links(images[0],images[1])
    (g,w),r2=links(images[1],images[2])
    u=v&(remap(w.astype('float32'),f)>.999)
    b=remap(p[1],f);c=remap(remap(p[2],g),f)
    return {'S4':p[0],'pair':(p[0]+v*b)/(1.+v),'trio':(p[0]+v*b+u*c)/(1.+v+u)},[r1,r2],[v.mean(),u.mean()]
def region(key):
    a,b,c,d=cfg['boxes'][key]
    images=[np.ascontiguousarray(read(i)[a:b,c:d]) for i in [31,30,29]]
    m,r,coverage=maps(images)
    print(key,'flow coverage',coverage)
    return images,m,r,y[a:b,c:d]
def show(name,x,mask,gt=None):
    rgb=np.repeat((x//2)[:,:,None],3,axis=2)
    if gt is None:rgb[mask]=[0,240,200]
    else:
        rgb[mask&gt]=[40,220,116];rgb[mask&~gt]=[255,65,74];rgb[~mask&gt]=[46,160,255]
    Image.fromarray(rgb).save(out/(name+'.png'))
_,m,_,gt=region('val')
rows=[]
for name in m:
    for t in [.3,.2,.4,.5,.6,.7]:
        rows.append(dict(method=name,threshold=t,**metrics(gt,m[name]>t)))
table('validation.csv',rows)
def top(names):return max((r for r in rows if r['method'] in names),key=lambda r:r['Dice'])
single=top(['S4']);multi=top(['pair','trio'])
print('LOCKED',single,multi)
images,m,rev,gt=region('test')
orig=m['S4']>cfg['threshold']
assert np.array_equal(orig,np.array(Image.open(src/'prediction.png'))>0),'S4 prediction mismatch'
tests=[]
for label,k,t in [('original','S4',cfg['threshold']),('single',single['method'],single['threshold']),('fusion',multi['method'],multi['threshold'])]:
    pred=m[k]>t
    row=dict(label=label,method=k,threshold=t,**metrics(gt,pred))
    print('TEST',row);tests.append(row)
    if label!='single':show(label,images[0],pred,gt)
table('test.csv',tests)
# Separate illustration only, after evaluation. Never used in fusion.
seed=gt.astype('uint8')
for i,(p,ok) in enumerate(rev):
    seed=cv.remap(seed,p,None,cv.INTER_NEAREST)*ok
    show('manual_propagated_'+str(30-i),images[i+1],seed>0)
with zipfile.ZipFile(out/'review.zip','w',zipfile.ZIP_DEFLATED) as z:
    for path in out.iterdir():
        if path.suffix in ('.csv','.png'):z.write(path,path.name)
print('DONE',out/'review.zip')
