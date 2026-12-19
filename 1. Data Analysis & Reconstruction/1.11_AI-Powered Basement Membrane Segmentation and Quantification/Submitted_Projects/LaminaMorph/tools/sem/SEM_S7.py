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
start=time.monotonic()
torch.set_num_threads(3)
torch.manual_seed(111)
BATCH=2
out=Path('experiments')/time.strftime('SEM_S7_%Y%m%d_%H%M%S')
out.mkdir(parents=True)
print('OUTPUT',out,flush=True)
with zipfile.ZipFile('E4_0031.zip') as z:
    meta=json.loads(z.read('config.json'))
    assert meta['source']=='TEM E4 Fold 0 final'
    X=np.array(Image.open(io.BytesIO(z.read('0031.png'))))
    Y=(np.array(Image.open(io.BytesIO(z.read('mask.png'))))>0).astype('uint8')
    base=torch.load(io.BytesIO(z.read('tem.pt')),map_location='cpu',weights_only=True)
assert X.shape==Y.shape==(4068,4638) and Y.sum()==136179
boxes={'train':(0,4068,0,2630),'val':(0,4068,2758,3634),'test':(0,4068,3762,4638)}
model=TEMNet(meta['widths'])
model.load_state_dict(base)
model.to(device)
names={k for k in base if k.startswith(('up.4.','up.5.','up.6.','dec.4.','dec.5.','dec.6.','head.'))}
def zone(key):
    a,b,c,d=boxes[key]
    x=X[a:b,c:d].astype('float32');x=(x-x.mean())/max(x.std(),1e-6)
    return x,Y[a:b,c:d]
xt,yt=zone('train');xv,yv=zone('val')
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
def propagate(a,b,label,valid):
    h,w=a.shape
    xy=np.stack(np.meshgrid(np.arange(w),np.arange(h)),axis=-1).astype('float32')
    def flow(x,z):return cv.calcOpticalFlowFarneback(x,z,None,.5,5,31,5,7,1.5,0)
    f=flow(b,a);p=xy+f
    err=np.linalg.norm(f+cv.remap(flow(a,b),p,None,cv.INTER_LINEAR),axis=2)
    ok=(cv.remap(valid,p,None,cv.INTER_NEAREST)>0)&(err<2)
    ok[:16]=False;ok[-16:]=False;ok[:,:16]=False;ok[:,-16:]=False
    return cv.remap(label,p,None,cv.INTER_NEAREST)*ok,ok.astype('uint8')
def make(x,l,v):
    x=x.astype('float32')
    pos=np.argwhere(l>0)
    if len(pos)==0:raise ValueError('Empty propagated mask')
    return ((x-x.mean())/max(x.std(),1e-6),l,v,pos)
prev=np.ascontiguousarray(X[:,:2630]);label=yt.copy();valid=np.ones_like(label)
planes=[make(prev,label,valid)]
audit=[]
for i in range(30,24,-1):
    path=Path('data/raw/SEM_nxs_files')/f'03_Image_sequence_sorted_Hackathon{i:04d}.nxs'
    with h5py.File(path,'r') as h:
        ds=h['entry1/measurement/event1/image1/image_2d/real']
        assert ds.shape==X.shape and ds.dtype==np.uint8
        img=ds[:,:2630]
    label,valid=propagate(prev,img,label,valid)
    planes.append(make(img,label,valid));prev=img
    audit.append(dict(section=i,valid=float(valid.mean()),positive=int(label.sum())))
    print('TRAIN ONLY',audit[-1],flush=True)
    view=cv.cvtColor(img,cv.COLOR_GRAY2RGB);view[label>0]=(0,255,190)

    Image.fromarray(cv.resize(view,(658,1017),interpolation=cv.INTER_AREA)).save(out/f'preview_{i}.jpg',quality=92)
table('propagation.csv',audit)
def batch(n,step):
    xs=[];ys=[];ws=[]
    for z in range(2):
        idx=0 if n==1 or z==step%2 else 1+(step//2+epoch*20)%(n-1)
        x,l,v,pos=planes[idx];h,w=x.shape
        for attempt in range(12):
            if z==0:
                i,j=pos[random.randrange(len(pos))]
                i=int(np.clip(i-random.randrange(P),0,h-P));j=int(np.clip(j-random.randrange(P),0,w-P))
            else:i=random.randint(0,h-P);j=random.randint(0,w-P)
            sl=np.s_[i:i+P,j:j+P]
            if v[sl].mean()>.5:break
        pair=np.stack([x[sl],l[sl],v[sl]*(.5 if idx else 1.)]).astype('float32')
        pair=np.rot90(pair,random.randrange(4),axes=(1,2))
        if random.random()<.5:pair=pair[:,:,::-1]
        xs.append(pair[0]);ys.append(pair[1]);ws.append(pair[2])
    x=torch.from_numpy(np.stack(xs))[:,None].to(device)
    x=x*random.uniform(.9,1.1)+torch.randn_like(x)*random.uniform(0,.05)
    return x,torch.from_numpy(np.stack(ys)).long().to(device),torch.from_numpy(np.stack(ws)).to(device)
history=[];locked=[]
for n in [1,3,7]:
    model.load_state_dict(base)
    opt=torch.optim.AdamW([dict(params=[v for k,v in model.named_parameters() if k in names],lr=1e-4),dict(params=[v for k,v in model.named_parameters() if k not in names],lr=1e-5)])
    peak=-1;bad=0
    for epoch in range(1,21):
        random.seed(111+epoch);torch.manual_seed(111+epoch)
        losses=[];model.train()
        for step in range(40):
            a,b,w=batch(n,step);opt.zero_grad(set_to_none=True)
            logits=model(a);p=logits.softmax(1)[:,1]
            loss=(F.cross_entropy(logits,b,reduction='none')*w).sum()/w.sum()+1-((w*p*b).sum()+1)/((w*(.7*p+.3*b)).sum()+1)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            losses.append(loss.item())
        score=metrics(yv,predict(xv)>.3)['Dice']
        row=dict(planes=n,epoch=epoch,loss=float(np.mean(losses)),val_dice=score,elapsed_s=round(time.monotonic()-start,1))
        history.append(row);table('history.csv',history);print(row,flush=True)
        if score>peak:
            best=row.copy();peak=score;bad=0
            torch.save(model.state_dict(),out/f'best_{n}.pt')
        else:bad+=1
        if bad>=6:break
    locked.append(best);del opt
chosen=max(locked,key=lambda r:r['val_dice'])
print('LOCKED',chosen,flush=True);table('locked.csv',locked)
(out/'config.json').write_text(json.dumps(dict(boxes=boxes,selection=chosen,threshold=.3,experiment='S7',widths=meta['widths'])))
xe,ye=zone('test');tests=[]
for row in locked:
    n=row['planes']
    model.load_state_dict(torch.load(out/f'best_{n}.pt',map_location='cpu',weights_only=True))
    pred=predict(xe)>.3
    tests.append(dict(**row,**metrics(ye,pred)))
    print('TEST',tests[-1],flush=True)
    rgb=np.repeat((X[:,3762:]//2)[:,:,None],3,axis=2)
    g=ye.astype(bool)
    rgb[g&pred]=[40,220,116];rgb[g&~pred]=[46,160,255];rgb[~g&pred]=[255,65,74]
    Image.fromarray(rgb).save(out/f'overlay_{n}.png')
table('test.csv',tests)
with zipfile.ZipFile(out/'review.zip','w',zipfile.ZIP_DEFLATED) as z:
    for file in out.iterdir():
        if file.suffix in ('.csv','.json','.png','.jpg'):z.write(file,file.name)
print('DONE',out/'review.zip')
