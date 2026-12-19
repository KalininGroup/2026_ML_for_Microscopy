"""Train equal-step branches, or replay a saved checkpoint from the wave1 directory."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from unet import UNet

def load_field(path, name):
    gray = np.asarray(Image.open(path/'input'/name).convert('L'))[:512,:512].copy()
    mask = np.asarray(Image.open(path/'output'/name).convert('RGB'))[:512,:512].astype('int16')
    label = np.full(gray.shape, 255, np.uint8)
    for c, rgb in enumerate(([62,38,168], [20,190,184])):
        label[np.abs(mask-rgb).sum(-1)<30] = c
    return gray, label

def summarize(counts):
    counts = np.asarray(counts)
    recall = np.diag(counts)/counts.sum(1)
    precision = np.diag(counts)/counts.sum(0)
    iou = np.diag(counts)/(counts.sum(0)+counts.sum(1)-np.diag(counts))
    return dict(miou=iou.mean(), iou=iou.tolist(), precision=precision.tolist(), recall=recall.tolist())

def evaluate(model, path, names, dest):
    model.eval()
    dest.mkdir(parents=True,exist_ok=True)
    total = np.zeros((2,2),np.int64)
    stats=[]
    with torch.inference_mode():
        for name in names:
            gray,y=load_field(path,name)
            x=torch.from_numpy(gray).float()[None,None]/255
            p=model(x.cuda()).argmax(1)[0].cpu().numpy().astype(np.uint8)
            Image.fromarray(p).save(dest/name)
            k=y!=255
            counts=np.bincount(y[k]*2+p[k],minlength=4).reshape(2,2)
            total+=counts
            margin=100*(p[k].mean()-y[k].mean())
            stats.append(dict(name=name,counts=counts.tolist(),signed_pp=margin, **summarize(counts)))
    return dict(**summarize(total),frac_mae_pp=np.mean([abs(s['signed_pp']) for s in stats]),signed_pp=np.mean([s['signed_pp'] for s in stats]),fields=stats)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('branch',choices=['B0','continuation','dice','fraction'])
    parser.add_argument('--replay',choices=['validation','public-test'])
    args=parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.08)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(121)
    torch.use_deterministic_algorithms(True)
    net=UNet(c=8).to(device='cuda', memory_format=torch.channels_last)
    split=json.loads(Path('split.json').read_text())
    path=Path('inputs/training')
    names=split['validation']
    ckpt=Path('checkpoints')/(args.branch+'.pt')
    if args.replay:
        net.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['state'])
        if args.replay=='public-test':
            path=Path('inputs/testing')
            names=sorted(p.name for p in (path/'input').glob('*.png'))
            assert len(names)==7
        outdir=Path('replay')/args.replay
        times={}
    else:
        rng=np.random.default_rng(121 if args.branch=='B0' else 2121)
        if args.branch!='B0':
            net.load_state_dict(torch.load('checkpoints/B0.pt',map_location='cpu',weights_only=True)['state'])
        start=time.monotonic()
        pairs=[load_field(path,n) for n in split['train']]
        optimizer=torch.optim.AdamW(net.parameters(),lr=0.001 if args.branch=='B0' else 0.0005,weight_decay=1e-4)
        t=time.monotonic()
        losses=[]
        steps=360 if args.branch=='B0' else 240
        for step in range(steps):
            images,labels=[],[]
            for idx in rng.integers(len(pairs),size=4):
                i,j=rng.integers(385,size=2)
                x,y=[a[i:i+128,j:j+128] for a in pairs[idx]]
                if rng.random()<0.5: x,y=x[::-1],y[::-1]
                if rng.random()<0.5: x,y=x[:,::-1],y[:,::-1]
                images.append(x);labels.append(y)
            image=torch.from_numpy(np.stack(images)).cuda().float()[:,None]/255
            target=torch.from_numpy(np.stack(labels)).cuda().long()
            logits=net(image.contiguous(memory_format=torch.channels_last))
            loss=F.cross_entropy(logits.permute(0,2,3,1).reshape(-1,2),target.reshape(-1),ignore_index=255)
            if args.branch=='dice':
                prob=logits.softmax(1)[:,1]*(target!=255)
                mart=target==1
                loss=loss+0.5*(1-(2*(prob*mart).sum()+1)/(prob.sum()+mart.sum()+1))
            if args.branch=='fraction':
                valid = target != 255
                prob = logits.softmax(1)[:,1]
                denominator = valid.sum((1,2)).clamp_min(1)
                error = ((prob * valid).sum((1,2)) - (target == 1).sum((1,2))) / denominator
                loss = loss + error.abs().mean()
            optimizer.zero_grad();loss.backward();optimizer.step()
            losses.append(loss.item())
            if (step+1)%60==0:print(step+1,np.mean(losses[-60:]),round(time.monotonic()-t,2),flush=True)
        times=dict(load_s=t-start,fit_s=time.monotonic()-t,steps=steps,loss=losses)
        torch.save(dict(state=net.state_dict(),branch=args.branch,steps=steps),ckpt)
        outdir=Path('.')
    t=time.monotonic()
    report=evaluate(net,path,names,outdir/'maps'/args.branch)
    report.update(times,inference_and_scoring_s=time.monotonic()-t,checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest())
    report['peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved()
    (outdir/'metrics').mkdir(parents=True,exist_ok=True)
    (outdir/'metrics'/(args.branch+'.json')).write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k not in ('fields','loss')},flush=True)
if __name__=='__main__':main()
