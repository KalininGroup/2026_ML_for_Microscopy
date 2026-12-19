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
out=Path('experiments')/time.strftime('SEM_S4_%Y%m%d_%H%M%S')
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
delta=torch.load(Path(__file__).with_name('S3_decoder.pt'),map_location='cpu',weights_only=True)
names={k for k in base if k.startswith(('up.4.','up.5.','up.6.','dec.4.','dec.5.','dec.6.','head.'))}
assert names==set(delta)
model.load_state_dict(delta,strict=False)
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
def batch():
    h,w=yt.shape;xs=[];ys=[]
    for z in range(BATCH):
        if z%2==0:
            i,j=positive[random.randrange(len(positive))]
            i=int(np.clip(i-random.randrange(P),0,h-P));j=int(np.clip(j-random.randrange(P),0,w-P))
        else:i=random.randint(0,h-P);j=random.randint(0,w-P)
        pair=np.stack([xt[i:i+P,j:j+P],yt[i:i+P,j:j+P]])
        pair=np.rot90(pair,random.randrange(4),axes=(1,2))
        if random.random()<.5:pair=pair[:,:,::-1]
        xs.append(pair[0]);ys.append(pair[1])
    x=torch.from_numpy(np.stack(xs))[:,None].to(device)
    x=x*random.uniform(.9,1.1)+torch.randn_like(x)*random.uniform(0,.05)
    return x,torch.from_numpy(np.stack(ys)).long().to(device)


positive=np.argwhere(yt)
history=[]
best=-1
def assess(tag,epoch,loss):
    global best,chosen
    p=predict(xv)
    scores={t:metrics(yv,p>t)['Dice'] for t in (.5,.6,.7,.8,.9,.95,.4,.3)}
    th=max(scores,key=scores.get)
    row=dict(run=tag,epoch=epoch,loss=loss,val_dice=scores[th],threshold=th,val_at_half=scores[.5],elapsed_s=round(time.monotonic()-start,1))
    print(row,flush=True)
    history.append(row);table('history.csv',history)
    if scores[th]>best:
        chosen=row.copy();best=scores[th]
        torch.save(model.state_dict(),out/'tmp.pt')
        os.replace(out/'tmp.pt',out/'best.pt')
    return scores[th]
assess('S3',0,None)
for tag in ['decoder','full']:
    if time.monotonic()-start>2880:break
    model.load_state_dict(base)
    if tag=='decoder':model.load_state_dict(delta,strict=False)
    for k,v in model.named_parameters():v.requires_grad_(tag=='full' or k in names)
    fast=[v for k,v in model.named_parameters() if k in names]
    groups=[dict(params=fast,lr=5e-5 if tag=='decoder' else 1e-4)]
    if tag=='full':groups.append(dict(params=[v for k,v in model.named_parameters() if k not in names],lr=1e-5))
    opt=torch.optim.AdamW(groups)
    peak=-1;bad=0
    for epoch in range(1,21):
        random.seed(111+epoch);torch.manual_seed(111+epoch)
        losses=[];model.train()
        for step in range(40):
            if time.monotonic()-start>2880:break
            a,b=batch();opt.zero_grad(set_to_none=True)
            logits=model(a);p=logits.softmax(1)[:,1]
            tp=(p*b).sum()
            loss=F.cross_entropy(logits,b)+1-(tp+1)/(.70*p.sum()+.30*b.sum()+1)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            losses.append(loss.item())
        if len(losses)<40:break
        score=assess(tag,epoch,float(np.mean(losses)))
        if score>peak:peak=score;bad=0
        else:bad+=1
        if bad>=6:break
    del opt
print('LOCKED',chosen,flush=True)
model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True))
xe,ye=zone('test')
prob=predict(xe)
pred=prob>chosen['threshold']
stats=metrics(ye,pred)
assert ye.sum()==6791
print('TEST',stats,flush=True)
table('test.csv',[dict(**chosen,**stats)])
Image.fromarray(pred.astype('uint8')*255).save(out/'prediction.png')
rgb=np.repeat((X[:,3762:]//2)[:,:,None],3,axis=2)
g=ye.astype(bool)
rgb[g&pred]=[40,220,116];rgb[g&~pred]=[46,160,255];rgb[~g&pred]=[255,65,74]
Image.fromarray(rgb).save(out/'overlay.png')
cfg=dict(meta,selection=chosen,boxes=boxes,threshold=chosen['threshold'],section='0031',experiment='S4')
(out/'config.json').write_text(json.dumps(cfg,indent=2))
with zipfile.ZipFile(out/'review.zip','w',zipfile.ZIP_DEFLATED) as z:
    for n in ['history.csv','test.csv','config.json','prediction.png','overlay.png']:z.write(out/n,n)
print('DONE',out/'review.zip',flush=True)
