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
out=Path('experiments')/time.strftime('SEM_S6_%Y%m%d_%H%M%S')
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
def stack(key):
    a,b,c,d=cfg['boxes'][key]
    planes=[];valid=[];fields=[]
    for i in range(31,24,-1):
        print('Reading',key,i,flush=True)
        x=np.ascontiguousarray(read(i)[a:b,c:d])
        z=x.astype('float32')
        p=predict((z-z.mean())/max(z.std(),1e-6))
        ok=np.ones_like(x,bool)
        if planes:
            fields.append(links(prev,x)[0])
            for f,v in reversed(fields):
                p=remap(p,f)
                ok=v&(remap(ok.astype('float32'),f)>.999)
        else: original=x
        planes.append(p);valid.append(ok);prev=x
        print('valid fraction',ok.mean())
    return original,planes,valid,y[a:b,c:d]
def fuse(p,v,n,method):
    if n==1:return p[0]
    if method=='median':
        return np.nanmedian(np.stack([np.where(b,a,np.nan) for a,b in zip(p[:n],v[:n])]),axis=0)
    if method=='vote':
        count=sum(b.astype('uint8') for b in v[:n])
        votes=sum(((a>.3)&b).astype('uint8') for a,b in zip(p[:n],v[:n]))
        return votes/count
    if method=='mean':
        return sum(a*b for a,b in zip(p[:n],v[:n]))/(1.+sum(b.astype('uint8') for b in v[1:n]))
    w=[b.astype('float32')*(.70**i) for i,b in enumerate(v[:n])]
    return sum(a*b for a,b in zip(p,w))/sum(w)
def clean(m,minimum):
    if not minimum:return m
    _,lab,stats,_=cv.connectedComponentsWithStats(m.astype('uint8'),connectivity=8)
    keep=stats[:,cv.CC_STAT_AREA]>=minimum
    keep[0]=False
    return keep[lab]
def search():
    _,p,v,g=stack('val')
    rows=[]
    for n in [1,2,3,5,7]:
        for method in (['mean'] if n==1 else ['mean','weighted','median','vote']):
            z=fuse(p,v,n,method)
            for t in ([.49] if method=='vote' else [.2,.3,.4]):
                for size in [0,150]:
                    rows.append(dict(n=n,method=method,threshold=t,min_px=size,**metrics(g,clean(z>t,size))))
        print('Validation up to',n,max(rows,key=lambda r:r['Dice']))
    table('validation.csv',rows)
    def pick(cond):return max(filter(cond,rows),key=lambda r:r['Dice'])
    selected={f'{n}planes_{t}':pick(lambda r:r['n']==n and r['method']=='mean' and r['min_px']==0 and r['threshold']==t) for n in [1,3] for t in [.2,.3]}
    selected['single_control']=pick(lambda r:r['n']==1)
    selected['S6']=pick(lambda r:r['n']>1)
    table('locked.csv',[dict(label=k,**r) for k,r in selected.items()])
    print('LOCKED',selected['S6'],flush=True)
    return selected
def evaluate(selected):
    x,p,v,g=stack('test')
    assert np.array_equal(p[0]>.3,np.array(Image.open(src/'prediction.png'))>0)
    rows=[]
    for k,r in selected.items():
        m=clean(fuse(p,v,r['n'],r['method'])>r['threshold'],r['min_px'])
        row=dict(label=k,n=r['n'],method=r['method'],threshold=r['threshold'],min_px=r['min_px'],**metrics(g,m))
        print('TEST',row);rows.append(row)
        if k=='3planes_0.2':assert (row['TP'],row['FP'])==(3248,21938),'S5 mismatch'
        if k in ['S6','single_control']:
            rgb=np.repeat((x//2)[:,:,None],3,axis=2)
            rgb[g&m]=[40,220,116];rgb[g&~m]=[46,160,255];rgb[~g&m]=[255,65,74]
            Image.fromarray(rgb).save(out/(k+'.png'))
    table('test.csv',rows)
if __name__=='__main__':
    evaluate(search())
    with zipfile.ZipFile(out/'review.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in out.iterdir():
            if path.suffix in ('.csv','.png'):z.write(path,path.name)
    print('DONE',out/'review.zip')
