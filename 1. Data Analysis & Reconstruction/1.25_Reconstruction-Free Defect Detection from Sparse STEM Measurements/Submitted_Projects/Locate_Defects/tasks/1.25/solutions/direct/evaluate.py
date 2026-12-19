"""Use validation once to freeze all settings. Test only reads the lock."""
import sys,time,hashlib,json,os
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from model import ROOT,VAL,TEST,RATES,frame,labels,fixed_mask,UNet,observed,reconstruct,inputs,device_setup

METHODS=('classical','recon','aware','direct')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def classical(r):
    # WSe2 lattice in train images: one dim central site between three brighter
    # columns; compare with six same-sublattice neighbors and three voids.
    a=torch.arange(-4,5,device=r.device,dtype=r.dtype)
    g=torch.exp(-.5*(a/1.35)**2)
    g=g/g.sum()
    s=F.conv2d(F.conv2d(r,g.view(1,1,1,-1),padding=(0,4)),g.view(1,1,-1,1),padding=(4,0))
    t=F.pad(s,(16,16,16,16),mode='replicate')
    def avg(offsets):
        h,w=s.shape[-2:]
        return sum(t[:,:,16+y:16+y+h,16+x:16+x+w] for x,y in offsets)/len(offsets)
    w=avg([(-9,0),(5,8),(5,-8)])
    void=avg([(9,0),(-5,8),(-5,-8)])
    peers=avg([(0,16),(0,-16),(14,8),(-14,8),(14,-8),(-14,-8)])
    return peers-s+.7*(w-void)

def load(method,step,device):
    if method=='classical':
        return None
    net=UNet()
    net.load_state_dict(torch.load(ROOT/f'{method}-{step}.pt',map_location='cpu',weights_only=True))
    return net.to(device,memory_format=torch.channels_last).eval()

@torch.no_grad()
def detect(x,m,method,net,device,threshold=-float('inf')):
    # Wall time starts with a sparse-value canvas and known mask in host memory.
    z=torch.as_tensor(x,device=device,dtype=torch.float32)[None,None]
    mask=torch.as_tensor(m,device=device,dtype=torch.float32)[None,None]
    r=observed(z,mask) if method=='direct' else reconstruct(z,mask)
    scores=classical(r) if net is None else net(inputs(r,mask,method in ('aware','direct')))
    _,idx=F.max_pool2d(scores,17,1,8,return_indices=True)
    loc=(idx.flatten()==torch.arange(scores.numel(),device=device)) & (scores.flatten()>=threshold)
    keep=torch.where(loc)[0]
    out=torch.stack([keep%scores.shape[-1]+.5,keep//scores.shape[-1]+.5,scores.flatten()[keep]],1)
    return out.cpu().numpy()

def matches(peaks,truth):
    # 17-wide peak filter guarantees centers >8 px apart (ties go to first).
    # Thus 4-px disks do not intersect, so choosing the nearest label is exact.
    if len(peaks)>1:
        assert cKDTree(peaks[:,:2]).query(peaks[:,:2],k=2)[0][:,1].min()>8
    dist,idx=cKDTree(truth).query(peaks[:,:2])
    return dist<=4,dist,idx

def tune(scores,flags,total):
    order=np.argsort(-scores)
    last=np.r_[np.diff(scores[order])!=0,True]
    f=2*np.cumsum(flags[order])/(total+np.arange(1,len(order)+1))
    j=np.argmax(f*last)
    return float(f[j]),float(scores[order[j]])

def metrics(n,k,hits):
    t=len(hits)
    return dict(gt=n,pred=k,tp=t,precision=t/max(1,k),recall=t/n,f1=2*t/(n+k),
                mean_px=float(np.mean(hits)) if t else None,median_px=float(np.median(hits)) if t else None)

def prepare(ids,seeds):
    scans={i:frame(i) for i in ids}
    truth={i:labels(i) for i in ids}
    masks={(i,s,r):fixed_mask(i,r,s) for i in ids for s in seeds for r in RATES}
    return scans,truth,masks

def validate(device):
    scans,truth,masks=prepare(VAL,[0])
    rows=[]
    for method in ('direct',):
        for step in ([0] if method=='classical' else [1500,3000,4500]):
            net=load(method,step,device)
            for rate in RATES:
                values=[]
                flags=[]
                for i in VAL:
                    m=masks[i,0,rate]
                    p=detect(np.where(m,scans[i],0),m,method,net,device)
                    values.extend(p[:,2])
                    flags.extend(matches(p,truth[i])[0])
                f,th=tune(np.array(values),np.array(flags),sum(map(len,truth.values())))
                rows.append(dict(method=method,step=step,rate=rate,f1=f,threshold=th))
                print(rows[-1],flush=True)
    lock=json.loads((ROOT/'prior.json').read_text())
    for method in ('direct',):
        pick=max((a for a in rows if a['rate']==25 and a['method']==method),key=lambda a:a['f1'])
        step=pick['step']
        lock[method]=dict(step=step,thresholds={str(a['rate']):a['threshold'] for a in rows if a['method']==method and a['step']==step},
                          sha=sha(ROOT/f'{method}-{step}.pt') if step else None)
    lock['files']={k:sha(ROOT/k) for k in ('evaluate.py','model.py','train.py','protocol.md','prior.json','images.sha256','bbox.sha256')}
    (ROOT/'validation.json').write_text(json.dumps(rows,indent=2))
    (ROOT/'lock.json').write_text(json.dumps(lock,indent=2))

def test(device):
    lock=json.loads((ROOT/'lock.json').read_text())
    for k,v in lock['files'].items():
        assert sha(ROOT/k)==v
    nets={}
    for method in METHODS:
        step=lock[method]['step']
        if step:
            assert sha(ROOT/f'{method}-{step}.pt')==lock[method]['sha']
        nets[method]=load(method,step,device)
        for _ in range(5):
            detect(np.zeros((1024,1024),np.uint8),fixed_mask(0,25,0),method,nets[method],device,0.)
    scans,truth,masks=prepare(TEST,[1,2,3])
    cases=[]
    predictions={}
    for j,((i,s,r),m) in enumerate(masks.items()):
        canvas=np.where(m,scans[i],0)
        for method in METHODS[(j//3)%len(METHODS):]+METHODS[:(j//3)%len(METHODS)]:
            th=lock[method]['thresholds'][str(r)]
            if device=='cuda': torch.cuda.synchronize()
            start=time.perf_counter()
            p=detect(canvas,m,method,nets[method],device,th)
            if device=='cuda': torch.cuda.synchronize()
            ms=1000*(time.perf_counter()-start)
            ok,dists,ix=matches(p,truth[i])
            kept=dists[ok].tolist()
            predictions[f'{method}_{i}_{s}_{r}']=p
            row=dict(method=method,id=i,seed=s,rate=r,ms=ms,mask_sha=hashlib.sha256(np.packbits(m).tobytes()).hexdigest(),
                     observed=int(m.sum()),hits=kept,**metrics(len(truth[i]),len(p),kept))
            cases.append(row)
    for (i,s,r),m in masks.items():
        hidden=np.where(m,scans[i].astype(np.float32),np.nan)
        th=lock['direct']['thresholds'][str(r)]
        assert np.array_equal(predictions[f'direct_{i}_{s}_{r}'],detect(hidden,m,'direct',nets['direct'],device,th))
    print('All 180 direct NaN interventions passed')
    summary=[]
    for r in RATES:
        for method in METHODS:
            c=[a for a in cases if a['method']==method and a['rate']==r]
            ms=[a['ms'] for a in c]
            summary.append(dict(rate=r,method=method,ms_p50=float(np.median(ms)),ms_p90=float(np.percentile(ms,90)),**metrics(
                sum(a['gt'] for a in c),sum(a['pred'] for a in c),sum((a['hits'] for a in c),[]))))
            print(summary[-1])
    np.savez_compressed(ROOT/'predictions.npz',**predictions)
    (ROOT/'cases.json').write_text(json.dumps(cases))
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    device=device_setup()
    print(os.getpid(),device,torch.__version__)
    {'validate':validate,'test':test}[sys.argv[1]](device)
    print('GPU reserved MiB',torch.cuda.max_memory_reserved()/2**20)
