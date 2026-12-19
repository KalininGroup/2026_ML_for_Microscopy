#!/usr/bin/env python3
"""Prospective sparse-window pilot. Self-contained synthetic data, no external inputs.

Use --smoke with a new folder for a tiny non-scientific run. A full run requires
separate compute authorization. Resume only one's own trusted local folder.
"""
import time
START = time.monotonic()
START_WALL = time.time()
import argparse
import copy
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import uuid

os.umask(0o077)
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS",
             "NUMBA_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name]="1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK","1")
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
NAMESPACE="window-gain-20261216-pilot-01"
NAMES=("direct","completed","radial","profile","normalized","linear")
LAWS=("A","B")
WIDTH=15
M=45
CAP_BYTES=490_000_000
SOURCE=Path(__file__).resolve()
SOURCE_DIGEST=hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def key(*parts):
    value='/'.join([NAMESPACE]+list(map(str,parts)))
    return int(hashlib.sha256(value.encode()).hexdigest()[:15],16)


def sha(path):
    assert path.is_file() and not path.is_symlink()
    h=hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(1<<20),b''):
            h.update(buf)
    return h.hexdigest()


def emit(path,writer,replace=False):
    """Commit inside a single writer's directory, preserving all sealed files."""
    if path.is_symlink() or (path.exists() and not replace):
        raise FileExistsError(path.name)
    tmp=path.with_name(".txn-"+uuid.uuid4().hex)
    with tmp.open("xb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def write(path,doc,replace=False):
    b=json.dumps(doc,sort_keys=True,indent=1,allow_nan=False).encode()+b'\n'
    emit(path,lambda f:f.write(b),replace)


def read(path):
    assert path.is_file() and not path.is_symlink()
    return json.loads(path.read_bytes())


def save(path,obj,replace=False):
    emit(path,lambda f:torch.save(obj,f),replace)


def load(path):
    assert path.is_file() and not path.is_symlink()
    return torch.load(path,map_location='cpu',weights_only=True)


def seal(folder,tag,files):
    paths=sorted(files)
    assert len(paths)==len(set(paths)) and paths
    doc={str(q.relative_to(folder)):sha(q) for q in paths}
    path=folder/(tag+'.seal.json')
    write(path,doc)
    return sha(path)


def verify(folder,tag):
    path=folder/(tag+'.seal.json')
    files=read(path)
    assert files
    for n,h in files.items():
        e=folder/n
        assert not Path(n).is_absolute() and '..' not in Path(n).parts and sha(e)==h
    return sha(path)


def freeze_tensor(x):
    if torch.is_tensor(x):
        return x.detach().cpu().contiguous().clone()
    if isinstance(x,dict):
        return {k:freeze_tensor(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return type(x)(freeze_tensor(v) for v in x)
    return x


def clock_cpu():
    return time.process_time()+sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])


class Trial:
    """Wall reservation includes interrupted work, startup and teardown allowance."""
    def __init__(self,args,root):
        self.root=root
        self.a=args
        self.smoke=args.smoke
        self.kind='plumbing' if self.smoke else 'prospective'
        self.L=4 if self.smoke else 8
        self.sites=self.L**2
        self.btrain=4 if self.smoke else 16
        self.steps=4 if self.smoke else 640
        self.batch=4 if self.smoke else 32
        self.n=8 if self.smoke else 1024
        self.alpha_rank=1 if self.smoke else 25
        self.reps=40 if self.smoke else 10000
        self.device=torch.device(args.device)
        self.gen=torch.device('cuda' if args.device=='cuda' else 'cpu')
        self.limit=900 if args.device=='mps' else 360
        self.start_file=root/'protocol.json'
        self.ledger=root/'wall.json'
        if args.device=='cuda' and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        if args.device=='mps' and not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        if args.device=='cuda':
            torch.backends.cudnn.benchmark=False
            torch.backends.cudnn.deterministic=True
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        protocol=dict(source=SOURCE_DIGEST,namespace=NAMESPACE,mode=self.kind,
            torch=str(torch.__version__),python=sys.version.split()[0],
            device=args.device,simulation_device=self.gen.type,
            processor=torch.cuda.get_device_name(0) if args.device=='cuda' else args.device,
            cpu_threads=torch.get_num_threads(),wall_cap_s=self.limit,grid=self.L,
            positions=self.sites*M,training_steps=self.steps,train_fields_per_step=self.btrain,
            calibration_per_law=self.n,calibration_order=self.alpha_rank,tests_per_law=self.n*2,
            batch=self.batch,bootstrap=self.reps,names=list(NAMES),dtype='float32',
            supplied_positions=True,no_external_data=True)
        self.previous=0.
        self.epoch=START_WALL
        self.cpu_previous=0.
        self.resumes=0
        if args.resume:
            if (root/'complete.seal.json').exists() or (root/'complete.json').exists():
                raise RuntimeError('A terminal run cannot be resumed')
            if read(self.start_file)!=protocol:
                raise RuntimeError('Cannot resume with a changed source, mode, budget or backend')
            ledger=read(self.ledger)
            self.epoch=ledger['initial_wall_time']
            if START_WALL<self.epoch:raise RuntimeError('Clock moved backward')
            self.previous=max(ledger['reserved_seconds'],START_WALL-self.epoch)
            self.cpu_previous=ledger['cpu_seconds']
            self.resumes=int(ledger['resumes'])+1
        else:
            write(self.start_file,protocol)
        self.last=-100.
        self.guard(force=True)
        signal.alarm(max(1,int(self.limit-self.used()-1)))
        self.progress('resume' if args.resume else 'start',self.kind)
        self.logstep('session','open')

    def logstep(self,label,event):
        self.sync()
        record=dict(stage=label,event=event,session=self.resumes,elapsed_s=self.used(),
                    cpu_s=self.cpu(),wall_time=time.time())
        with (self.root/'stages.jsonl').open('a') as f:
            print(json.dumps(record,sort_keys=True),file=f,flush=True)
            os.fsync(f.fileno())

    def used(self):
        return self.previous+time.monotonic()-START

    def cpu(self):
        return self.cpu_previous+clock_cpu()

    def progress(self,*words):
        line=' '.join(map(str,words))+' · %.2fs cumulative wall'%self.used()
        with (self.root/'progress.log').open('a') as f:print(line,file=f)
        print(line,flush=True)

    def sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize()
        if self.device.type=='mps':torch.mps.synchronize()

    def guard(self,force=False):
        val=self.used()
        if val>=self.limit-5 or (self.root/'STOP').exists():
            raise RuntimeError('Work cap or STOP reached. Partial results are inconclusive.')
        if force or val>=self.last+4:
            reserved=min(self.limit,val+15)
            write(self.ledger,dict(initial_wall_time=self.epoch,reserved_seconds=reserved,cpu_seconds=self.cpu(),resumes=self.resumes),True)
            occupied=sum(f.stat().st_size for f in self.root.rglob('*') if f.is_file())
            if occupied>CAP_BYTES-8_000_000:raise RuntimeError('Storage safety margin reached')
            self.last=val

    def pause(self,name):
        if self.a.smoke_pause==name:
            self.progress('toy pause',name)
            raise SystemExit(0)


def cpu_grid(side):
    y,x=torch.meshgrid(torch.arange(-7,8),torch.arange(-7,8),indexing='ij')
    indexes=torch.stack([torch.nonzero(((x+2*y)%5==p).flatten()).flatten() for p in range(5)])
    assert indexes.shape==(5,M) and indexes.unique().numel()==WIDTH**2
    coords=torch.stack([x,y],-1).reshape(-1,2)
    i,j=torch.meshgrid(torch.arange(side),torch.arange(side),indexing='ij')
    centers=torch.stack((12+18*j+9*(i%2),12+torch.round(i*(9*math.sqrt(3))).long()),-1).reshape(-1,2)
    points=(centers[:,None,:]+coords[None,:,:]).reshape(-1,2)
    assert points.unique(dim=0).shape[0]==side*side*225
    return indexes,coords.float(),centers.float()


class Geometry:
    """Known nominal grid only. No ground-truth displacements or population labels."""
    def __init__(self,q):
        idx,uv,c=cpu_grid(q.L)
        self.idx=idx.to(q.gen)
        self.xy=uv[idx].to(q.gen)
        self.centers=c.to(q.gen)
        self.phase0=(c[:,0]+2*c[:,1]).long().to(q.gen)
        self.vec=torch.tensor([[0.,-6*math.sqrt(3.)],[9.,3*math.sqrt(3.)],[-9.,3*math.sqrt(3.)]])
        x,y=uv.T
        r2=x*x+y*y
        neighbors=((uv[:,None,:]-self.vec[None,:,:])**2).sum(-1)
        center=torch.exp(-r2/8.)
        outer=torch.exp(-neighbors/8.).sum(-1)
        self.maps=torch.stack((center,outer),0).reshape(1,2,WIDTH,WIDTH).to(q.gen)
        self.vec=self.vec.to(q.gen)
        w=torch.tensor([1.,4.,6.,4.,1.])
        self.kernel=(w[:,None]*w[None,:]).reshape(1,1,5,5).to(q.gen)
        coverage=torch.zeros(5,225).scatter_(1,idx,1.).reshape(5,1,WIDTH,WIDTH)
        assert torch.all(F.conv2d(coverage,self.kernel.cpu(),padding=2)>0)
        self.norm=F.conv2d(coverage,self.kernel.cpu(),padding=2).to(q.gen)
        self.templates=self.library(uv,idx,q.gen)
        inside=torch.exp(-r2[idx]/8.)
        annulus=((r2[idx]>=16.)&(r2[idx]<=36.)).float()
        self.radial=(annulus/annulus.sum(1,keepdim=True)-inside/inside.sum(1,keepdim=True)).to(q.gen)

    def library(self,uv,idx,device):
        # The fitted intensity profiles have only a common gain and background.
        # Search over 27 imperfect registration and blur approximations per occupancy.
        W=self.vec.cpu()
        bank=[]
        for mass in (1.,.5):
            for blur in (1.45,1.9,2.35):
                for dx in (-.9,0.,.9):
                    for dy in (-.9,0.,.9):
                        off=uv-torch.tensor([dx,dy])
                        se=torch.exp(-off.square().sum(-1)/(2*blur*blur))
                        near=torch.exp(-(off[:,None,:]-W).square().sum(-1)/(2*blur*blur)).sum(-1)
                        bank.append(near+.55*mass*se)
        lib=torch.stack(bank,1)[idx]
        lib=lib-lib.mean(1,keepdim=True)
        return F.normalize(lib,dim=1).permute(1,0,2).reshape(M,-1).contiguous().to(device)


def rng(q,*parts):
    g=torch.Generator(device=q.gen)
    g.manual_seed(key(q.kind,*parts))
    return g


def simulate(q,geo,split,law,batch):
    """Forward models are deliberately imperfect and share a nominal lattice family."""
    train=split=='fit'
    b=q.btrain if train else q.batch
    n=q.sites
    prefix=(split,law,batch)
    def generator(tag):return rng(q,*prefix,tag)
    m=generator("support")
    phase=(torch.randint(5,(b,1),generator=m,device=q.gen)-geo.phase0[None,:])%5
    obs_xy=geo.xy[phase]
    x=obs_xy[...,0]
    y=obs_xy[...,1]
    # Labels are independent of the sampling phase and never used to index the support.
    if train:
        pr=x.new_tensor([0.,.018,.06,.15])[torch.randint(4,(b,1),device=q.gen,generator=generator('burden'))]
        target=(torch.rand((b,n),generator=generator('labels'),device=q.gen)<pr)
    else:
        if split=='cal':
            which=torch.full((b,),-1,dtype=torch.long,device=q.gen)
        else:
            order=torch.randperm(q.n*2,generator=torch.Generator().manual_seed(key(q.kind,'test',law,'order')))
            positive=(order[batch*b:(batch+1)*b]<q.n).to(q.gen)
            candidate=torch.randint(n,(b,),device=q.gen,generator=generator('label'))
            which=torch.where(positive,candidate,-1)
        target=which[:,None]==torch.arange(n,device=q.gen)[None,:]
    g=generator("nuisance")
    def uniform(lo,hi,spatial=False):
        return lo+(hi-lo)*torch.rand(b,n if spatial else 1,1,generator=g,device=q.gen)
    def normal():return torch.randn(b,n,1,generator=g,device=q.gen)
    shift=law=='B'
    global_jitter=.87 if shift else .68
    local_jitter=.35 if shift else .23
    dx=uniform(-global_jitter,global_jitter)+normal()*local_jitter
    dy=uniform(-global_jitter,global_jitter)+normal()*local_jitter
    width=uniform(1.52,2.18) if not shift else uniform(1.55,2.24)
    width=width*torch.exp(.04*normal())
    xscale=uniform(.93,1.08) if not shift else uniform(.81,1.19)
    tilt=uniform(-.05,.05)
    gain=uniform(100.,185.)*torch.exp(.105*normal())
    dark=uniform(0.,1.,True)<(.16 if shift else .11)
    gain*=torch.where(dark,uniform(.48,.76,True),1.)
    se=uniform(.50,.60)*(1.-target[:,:,None].float()*uniform(.46,.54,True))
    bg=uniform(1.4,4.7)+uniform(0.,1.8,True)
    if q.smoke:
        # This namespace exercises the same tensor paths on smaller, artificial windows.
        gain=gain*.36
        width=width*.82
    a=x-dx
    d=y-dy
    if shift:
        # Smooth shear plus non-rigid line displacement. B includes four-point footprint integration.
        slope=uniform(-.055,.055)
        a=a-slope*d-.23*torch.sin(.94*d)
        left=x.new_tensor([-.25,.25,-.25,.25])
        right=x.new_tensor([-.25,-.25,.25,.25])
        a=(a[...,None]+left).flatten(-2)
        d=(d[...,None]+right).flatten(-2)
    ca,sa=torch.cos(tilt),torch.sin(tilt)
    rx=(a*ca+d*sa)
    ry=(-a*sa+d*ca)
    def spot(x0,y0):
        r2=((x0*xscale).square()+(y0/xscale).square())/width.square()
        if not shift:return torch.exp(-r2*.5)
        return .84*torch.exp(-r2*.5)+.16/(1.+.215*r2).square()
    v=se*spot(rx,ry)
    for j in range(3):
        v=v+spot(rx-geo.vec[j,0],ry-geo.vec[j,1])
    if shift:
        v=v.reshape(b,n,M,4).mean(-1)
    mu=gain*v+bg
    noise=generator("counts")
    eps=torch.randn(mu.shape,device=q.gen,generator=noise)
    if shift:
        strip=torch.randn((b,n,15),device=q.gen,generator=generator('stripes'))
        row_effect=strip.gather(2,(y.long()+7))*.75
        signal=torch.poisson(mu,generator=noise)+.75*eps+row_effect
    else:
        signal=mu+(mu+.55**2).sqrt()*eps
    packet=dict(values=signal,phase=phase)
    if train:
        return packet,target.float()
    if split=='cal':
        return packet,None
    offset=torch.cat((dx,dy),2)
    safe=which.clamp_min(0)
    point=geo.centers[safe]+offset[torch.arange(b,device=q.gen),safe,:]
    witness=dict(site=which,point=torch.where((which>=0)[:,None],point,torch.zeros_like(point)))
    return packet,witness


def centered(packet):
    z=packet['values']
    mu=z.mean((1,2),keepdim=True)
    v=(z-mu)
    return v/(v.square().mean((1,2),keepdim=True)+1e-6).sqrt()


def maps(packet,geo,fill):
    """Two measurements enter the network, an intensity plane and occupancy mask."""
    value=centered(packet).reshape(-1,M)
    phase=packet['phase'].flatten().long()
    idx=geo.idx[phase]
    im=value.new_zeros((len(idx),WIDTH*WIDTH)).scatter_(1,idx,value).view(-1,1,WIDTH,WIDTH)
    mask=value.new_zeros((len(idx),WIDTH*WIDTH)).scatter_(1,idx,1.).view(-1,1,WIDTH,WIDTH)
    if fill:
        smooth=F.conv2d(im,geo.kernel,padding=2)/geo.norm[phase]
        im=torch.where(mask>0.,im,smooth)
    return torch.cat((im,mask,geo.maps.expand(len(idx),-1,-1,-1)),1)


def radial(packet,geo):
    return (centered(packet)*geo.radial[packet['phase'].long()]).sum(-1)


def profiles(packet,geo):
    """Ideal positive scale and constant background are independently profiled out."""
    signal=centered(packet)
    b,n,_=signal.shape
    z=signal-signal.mean(-1,keepdim=True)
    phi=packet['phase'].reshape(-1).long()
    proj=(z.reshape(-1,M)@geo.templates).view(-1,5,2,27)
    projected=proj[torch.arange(len(phi),device=phi.device),phi]
    gain=projected.amax(-1).clamp_min(0.).square()
    diff=(gain[:,1]-gain[:,0]).view(b,n)
    return diff,diff/(z.square().sum(-1)+1.e-5)


def features(packet,geo):
    x,y=profiles(packet,geo)
    return torch.stack([radial(packet,geo),x,y],-1)


class Detector(nn.Module):
    """One logit per nominal site. No subpixel information from the reference."""
    def __init__(self):
        super().__init__()
        layers=[]
        channels=4
        for width,stride in [(16,1),(16,2),(32,2),(32,2)]:
            layers.extend([nn.Conv2d(channels,width,3,stride=stride,padding=1,bias=False),
                           nn.BatchNorm2d(width),nn.SiLU()])
            channels=width
        self.body=nn.Sequential(*layers)
        self.out=nn.Sequential(nn.Flatten(),nn.Linear(128,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,inp):
        return self.out(self.body(inp)).flatten()


def stats_update(stats,features,labels):
    x=features.detach().to('cpu',dtype=torch.float64).reshape(-1,3)
    y=labels.detach().to('cpu',dtype=torch.float64).flatten()
    all_x=torch.cat((torch.ones_like(y)[:,None],x),1)
    stats['gram'].add_(all_x.T@all_x)
    stats['right'].add_(all_x.T@y)


def discriminant(stats):
    gram=stats['gram']
    # Scale the diagonal penalty by empirical feature energy. Do not penalize the intercept.
    penalty=torch.diag(gram.diagonal().clamp_min(1.)*.003)
    penalty[0,0]=0.
    beta=torch.linalg.solve(gram+penalty, stats['right'])
    assert torch.isfinite(beta).all()
    return beta.float()


def same_init(q):
    torch.manual_seed(key(q.kind,'initialization'))
    a=Detector()
    b=copy.deepcopy(a)
    return [a.to(q.device),b.to(q.device)]


def monitored_models(q):
    root=q.root
    verify(root,'training')
    states=load(root/'weights.pt')
    assert states['updates']==q.steps
    nets=same_init(q)
    for net,w in zip(nets,states['networks']):
        net.load_state_dict(w,strict=True)
        net.eval()
    return nets,states['beta'].to(q.gen)


def fit(q,geo):
    r=q.root
    if (r/'training.seal.json').exists():
        verify(r,'training')
        q.progress('retained','training')
        return
    if (r/'weights.pt').exists():
        state=load(r/'weights.pt')
        assert state['updates']==q.steps and state['source']==SOURCE_DIGEST
        seal(r,'training',[r/'weights.pt',r/'optimizer.pt'])
        q.progress('retained','final training write')
        return
    checkpoint=r/'optimizer.pt'
    nets=same_init(q)
    optim=[torch.optim.AdamW(net.parameters(),lr=.0024,weight_decay=.004,foreach=False)
           for net in nets]
    step=0
    stats=dict(gram=torch.zeros(4,4,dtype=torch.float64),right=torch.zeros(4,dtype=torch.float64))
    trace=[]
    if checkpoint.exists():
        state=load(checkpoint)
        assert state['source']==SOURCE_DIGEST and state['mode']==q.kind
        step=state['step']
        stats=state['stats']
        trace=state['trace']
        assert 0<step<=q.steps
        for j in range(2):
            nets[j].load_state_dict(state['networks'][j])
            optim[j].load_state_dict(state['opt'][j])
        q.progress('retained paired updates',step)
    pos=torch.tensor(9.,device=q.device)
    elapsed=time.perf_counter()
    timers=[0.,0.]
    losses=[]
    while step<q.steps:
        q.guard()
        packet,labels=simulate(q,geo,'fit','A',step)
        stats_update(stats,features(packet,geo),labels)
        lr=.00012+.5*(.0024-.00012)*(1.+math.cos(math.pi*step/max(1,q.steps-1)))
        target=labels.to(q.device).flatten()
        loss_pair=[0.,0.]
        for m in ((0,1) if step%2==0 else (1,0)):
            begin=time.perf_counter()
            optim[m].param_groups[0]['lr']=lr
            x=maps(packet,geo,bool(m)).to(q.device)
            optim[m].zero_grad(set_to_none=True)
            logits=nets[m](x)
            loss=F.binary_cross_entropy_with_logits(logits,target,pos_weight=pos)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nets[m].parameters(),4.,foreach=False)
            optim[m].step()
            lossv=float(loss.detach().cpu().item())
            if not math.isfinite(lossv):raise ArithmeticError('Nonfinite training loss')
            loss_pair[m]=lossv
            q.sync()
            timers[m]+=time.perf_counter()-begin
        losses.append(loss_pair)
        step+=1
        if step%16==0 or step==q.steps:
            trace.append(dict(through=step,paired=len(losses),losses=losses,model_s=timers,
                              elapsed_s=time.perf_counter()-elapsed))
            state=freeze_tensor(dict(source=SOURCE_DIGEST,mode=q.kind,step=step,trace=trace,stats=stats,
                          networks=[n.state_dict() for n in nets],opt=[o.state_dict() for o in optim]))
            save(checkpoint,state,True)
            if step%64==0 or step==q.steps:q.progress('paired updates',step,'of',q.steps)
            losses=[]
            timers=[0.,0.]
            elapsed=time.perf_counter()
    for model in nets:
        for p in model.parameters():
            if not torch.isfinite(p.detach().cpu()).all():raise ArithmeticError('Nonfinite CNN')
    weights=dict(source=SOURCE_DIGEST,networks=state['networks'],updates=step,beta=discriminant(stats),
                 train_trace=trace,parameters=sum(v.numel() for v in nets[0].parameters()))
    save(r/'weights.pt',weights)
    q.guard(force=True)
    seal(r,'training',[r/'weights.pt',r/'optimizer.pt'])
    q.progress('training frozen')


def index_name(law,j):return f'{law}-{j:04d}'


def all_batches(q,split):
    count=q.n if split=='cal' else 2*q.n
    assert count%q.batch==0
    for j in range(count//q.batch):
        for law in LAW_ORDER(j):
            yield law,j


def LAW_ORDER(j):return LAWS if j%2==0 else LAWS[::-1]


def checked_batch(folder,split):
    marker=folder/'capture.seal.json'
    doc=read(marker)
    expected={'observation.pt'} if split=='cal' else {'observation.pt','witness.pt'}
    assert set(doc)==expected
    for k,h in doc.items():
        assert sha(folder/k)==h
    return marker


def evidence(q,split):
    """Certify the exact set of complete inputs and rehash the opaque tensor bytes."""
    r=q.root
    where=r/(split+'-input')
    tag=split+'-captured'
    verify(r,tag)
    expected=set()
    for law,j in all_batches(q,split):
        q.guard()
        marker=checked_batch(where/index_name(law,j),split)
        expected.add(str(marker.relative_to(r)))
    assert expected==set(read(r/(tag+'.seal.json')))


def capture(q,geo,split):
    base=q.root
    tag=split+'-captured'
    if (base/(tag+'.seal.json')).exists():
        evidence(q,split)
        q.progress('retained',split,'capture')
        return
    verify(base,'training')
    if split=='test':
        verify(base,'calibration')
    where=base/(split+'-input')
    where.mkdir(exist_ok=True)
    markers=[]
    for k,(law,j) in enumerate(all_batches(q,split)):
        q.guard()
        folder=where/index_name(law,j)
        if not folder.exists():
            # Commit packet and witness together. Never reuse an incomplete transaction.
            temp=where/('.txn-'+uuid.uuid4().hex)
            temp.mkdir()
            packet,witness=simulate(q,geo,split,law,j)
            saved=freeze_tensor(packet)
            saved['phase']=saved['phase'].to(torch.uint8)
            assert saved['values'].shape==(q.batch,q.sites,M)
            assert saved['values'].dtype==torch.float32 and torch.isfinite(saved['values']).all()
            save(temp/'observation.pt',saved)
            paths=[temp/'observation.pt']
            if split=='test':
                save(temp/'witness.pt',freeze_tensor(witness))
                paths.append(temp/'witness.pt')
            seal(temp,'capture',paths)
            temp.rename(folder)
        markers.append(checked_batch(folder,split))
        if (k+1)%32==0:q.progress(split,'captured batches',k+1)
    q.guard(force=True)
    seal(base,tag,markers)
    q.progress(split,'inputs frozen')


def score_one(name,packet,geo,q,nets,beta):
    # All paths include per-field normalization and their own preprocessing.
    if name in ('direct','completed'):
        i=int(name=='completed')
        pred=nets[i](maps(packet,geo,bool(i)).to(q.device))
        return pred.reshape(-1,q.sites)
    if name=='radial':
        return radial(packet,geo)
    if name=='profile':
        return profiles(packet,geo)[0]
    if name=='normalized':
        return profiles(packet,geo)[1]
    if name=='linear':
        return (features(packet,geo)@beta[1:])+beta[0]
    raise ValueError('Unknown reader')


@torch.inference_mode()
def forecast(q,geo,split):
    base=q.root
    tag=split+'-forecast'
    if (base/(tag+'.seal.json')).exists():
        verify(base,tag)
        q.progress('retained',split,'forecasts')
        return
    evidence(q,split)
    gates=None
    if split=='test':
        verify(base,'calibration')
        gates=read(base/'cutoffs.json')
    models,beta=monitored_models(q)
    dest=base/(split+'-predictions')
    dest.mkdir(exist_ok=True)
    committed=[]
    for k,(law,j) in enumerate(all_batches(q,split)):
        q.guard()
        identifier=index_name(law,j)
        slot=dest/identifier
        out=slot/'ranking.pt'
        folder=base/(split+'-input')/identifier
        datafile=folder/'observation.pt'
        observed_hash=read(folder/'capture.seal.json')['observation.pt']
        if slot.exists():
            verify(slot,'commit')
            old=load(out)
            assert old['source']==SOURCE_DIGEST and old['observed_hash']==observed_hash
            committed.extend([out,slot/'commit.seal.json'])
            continue
        assert sha(datafile)==observed_hash
        raw=load(datafile)
        assert set(raw)=={'values','phase'}
        q.sync()
        transfer=time.perf_counter()
        packet={k:v.to(q.gen) for k,v in raw.items()}
        q.sync()
        common_ms=(time.perf_counter()-transfer)*1000.
        entries={}
        order=list(range(len(NAMES)))
        p=k%len(order)
        for code in order[p:]+order[:p]:
            name=NAMES[code]
            q.sync()
            start=time.perf_counter()
            score=score_one(name,packet,geo,q,models,beta)
            best,choice=score.max(-1)
            best=best.contiguous().cpu().clone()
            choice=choice.contiguous().cpu().clone()
            issued={}
            if gates is not None:
                # Files are partitioned by law by the assessor. No model sees this metadata.
                # Calibration is the only point where the deployment law is supplied.
                issued['local']=best>gates[law][name]
                issued['source_only']=best>gates['A'][name]
            assert best.shape==(q.batch,) and torch.isfinite(score).all().item()
            q.sync()
            latency=common_ms+(time.perf_counter()-start)*1000.
            entries[name]=dict(score=best,choice=choice,issued=issued,batch_ms=latency)
        pending=dest/('.txn-'+uuid.uuid4().hex)
        pending.mkdir()
        save(pending/'ranking.pt',dict(source=SOURCE_DIGEST,observed_hash=observed_hash,entries=entries,
                                      common_transfer_ms=common_ms))
        seal(pending,'commit',[pending/'ranking.pt'])
        pending.rename(slot)
        committed.extend([out,slot/'commit.seal.json'])
        if (k+1)%32==0:q.progress(split,'scored batches',k+1)
    q.guard(force=True)
    seal(base,tag,committed)
    q.progress(split,'decisions frozen')


def calibrated(q):
    base=q.root
    if (base/'calibration.seal.json').exists():
        verify(base,'calibration')
        return
    verify(base,'cal-forecast')
    files=base/'cal-predictions'
    out={law:dict() for law in LAWS}
    for law in LAWS:
        by_arm={name:[] for name in NAMES}
        for j in range(q.n//q.batch):
            records=load(files/index_name(law,j)/'ranking.pt')['entries']
            for name in NAMES:
                by_arm[name].append(records[name]['score'])
        for name in NAMES:
            v=torch.cat(by_arm[name])
            assert len(v)==q.n and torch.isfinite(v).all().item()
            g=float(torch.sort(v,descending=True).values[q.alpha_rank-1])
            assert int((v>g).sum())<q.alpha_rank
            out[law][name]=g
    dst=base/'cutoffs.json'
    if not dst.exists():write(dst,out)
    assert read(dst)==out
    seal(base,'calibration',[dst,base/'cal-forecast.seal.json',base/'training.seal.json'])
    q.progress('all thresholds frozen')


def binomial_low(k,n,p):
    """P(Binomial(n,p) <= k) using log-probabilities for extreme tails."""
    if k<0:return 0.
    if k>=n or p<=0.:return 1.
    if p>=1.:return 0.
    logp,logq=math.log(p),math.log1p(-p)
    base=math.lgamma(n+1)
    return math.fsum(math.exp(base-math.lgamma(i+1)-math.lgamma(n-i+1)+
                        i*logp+(n-i)*logq) for i in range(k+1))


def upper95(k,n):
    if not 0<=k<=n or n<=0:raise ValueError('Invalid rate denominator')
    if k==n:return 1.
    lo,hi=0.,1.
    for _ in range(55):
        mid=(lo+hi)/2
        if binomial_low(k,n,mid)>.05:lo=mid
        else:hi=mid
    return hi


def gain_screen(gain,n):
    return 20*gain>=n


def sanity():
    assert upper95(39,1024)<=.05<upper95(40,1024)
    assert not gain_screen(51,1024) and gain_screen(52,1024)
    assert abs(upper95(0,1024)-(1-.05**(1/1024)))<1.e-13
    assert upper95(1024,1024)==1.
    check=torch.tensor([.1,1.,1.,1.01])
    assert (check>1.).tolist()==[False,False,False,True]


def safe_ratio(x,y):
    return x/y if y else None


def cnt(x):
    return int(x.sum().item())


def quantile(x,r):
    return float(torch.quantile(x.double(),r).item())


def numeric_table(folder,name,rows):
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    emit(folder/name,lambda f:f.write(stream.getvalue().encode()))


def resample(q,success):
    # One vector per positive parent. Preserve paired arms and re-select the best control.
    assert success.shape==(q.n,len(NAMES))
    generator=torch.Generator().manual_seed(key(q.kind,'paired-positive-bootstrap'))
    h=success.to(torch.float64)
    differences=[]
    for i in range(0,q.reps,128):
        q.guard()
        B=min(128,q.reps-i)
        ids=torch.randint(q.n,(B,q.n),generator=generator)+torch.arange(B)[:,None]*q.n
        w=torch.bincount(ids.flatten(),minlength=B*q.n).reshape(B,q.n).double()
        assert torch.all(w.sum(1)==q.n)
        s=w@h
        diff=s[:,0]-s[:,1:].amax(1)
        differences.append(diff/q.n)
    d=torch.cat(differences)
    return (quantile(d,.025),quantile(d,.975))


def scores(q,geo,law):
    docs=[]
    labels=[]
    offsets=[]
    times=[]
    for j in range(2*q.n//q.batch):
        q.guard()
        ident=index_name(law,j)
        inp=q.root/'test-input'/ident
        pred=q.root/'test-predictions'/ident/'ranking.pt'
        verified=read(inp/'capture.seal.json')
        assert verified['witness.pt']==sha(inp/'witness.pt')
        d=load(pred)
        assert d['observed_hash']==verified['observation.pt']
        witness=load(inp/'witness.pt')
        labels.append(witness['site'])
        offsets.append(witness['point'])
        docs.append(d['entries'])
    site=torch.cat(labels)
    point=torch.cat(offsets)
    present=site>=0
    assert cnt(present)==cnt(~present)==q.n
    assert point.shape==(2*q.n,2) and torch.isfinite(point).all()
    out=[]
    arrays={}
    nominal=geo.centers.cpu()
    gates=read(q.root/'cutoffs.json')
    for tag in (('local','source_only') if law=='B' else ('local',)):
        fields={}
        for a in NAMES:
            q.guard()
            pieces=[e[a] for e in docs]
            where=torch.cat([k['choice'] for k in pieces])
            value=torch.cat([k['score'] for k in pieces])
            issued=torch.cat([k['issued'][tag] for k in pieces])
            g=gates['A' if tag=='source_only' else law][a]
            assert torch.equal(issued,value>g)
            assert torch.all((where>=0)&(where<q.sites)) and torch.isfinite(value).all()
            # Distances are in original, unscaled detector pixels.
            distance=torch.linalg.vector_norm(nominal[where]-point,dim=1)
            top=present&(distance<=3.)
            hit=issued&top
            false=issued&~hit
            blank=issued&~present
            wrong=present&issued&~top
            assert cnt(false)==cnt(blank)+cnt(wrong)
            fields[a]=(hit,issued)
            k=cnt(hit)
            alarm=cnt(blank)
            calls=cnt(issued)
            ms=torch.tensor([p['batch_ms']/q.batch for p in pieces],dtype=torch.float64)
            if tag=='local':
                times.append(dict(law=law,arm=a,batch=q.batch,batches=len(ms),
                     mean_batch_amortized_ms=float(ms.mean()),median_batch_amortized_ms=quantile(ms,.5),
                     p95_batch_amortized_ms=quantile(ms,.95),total_scoring_ms=float(ms.sum())*q.batch))
            row=dict(law=law,calibration=tag,arm=a,threshold=g,fields=len(where),singletons=q.n,
                     intact=q.n,first_correct=cnt(top),first_recall=cnt(top)/q.n,
                     issued=calls,abstained=len(where)-calls,correct=k,missed=q.n-k,
                     silent_positive=cnt(present&~issued),wrong_positive=cnt(wrong),
                     false_calls=cnt(false),intact_alarms=alarm,intact_rate=alarm/q.n,
                     upper95=upper95(alarm,q.n),precision=safe_ratio(k,calls),recall=k/q.n,
                     mean_error_px=float(distance[hit].double().mean()) if k else None,
                     median_error_px=quantile(distance[hit],.5) if k else None,
                     p95_error_px=quantile(distance[hit],.95) if k else None,
                     inspections_per_1000_fields=1000*calls/len(where),
                     inspection_utility_four=k-4*cnt(false))
            assert row['missed']==row['wrong_positive']+row['silent_positive']
            assert row['correct']+row['false_calls']==row['issued']
            out.append(row)
        arrays[tag]=dict(hit=torch.stack([fields[a][0] for a in NAMES],1),
                         issued=torch.stack([fields[a][1] for a in NAMES],1))
    return out,arrays,present,times


def grade(q,geo):
    r=q.root
    if (r/'grading.seal.json').exists():
        verify(r,'grading')
        q.progress('retained','grading')
        return
    assert (r/'test-forecast.seal.json').is_file()
    evidence(q,'test')
    for name in ('training','calibration','test-captured','test-forecast'):
        verify(r,name)
    dest=r/'aggregate'
    if dest.exists():
        verify(dest,'resolutions')
        seal(r,'grading',[dest/'resolutions.seal.json'])
        return
    temp=r/('.txn-'+uuid.uuid4().hex)
    temp.mkdir()
    summary=[]
    clocks=[]
    pairs=[]
    stats={}
    for law in LAWS:
        rows,fields,positive,timing=scores(q,geo,law)
        summary+=rows
        clocks+=timing
        for calibration,arr in fields.items():
            h=arr['hit'][positive]
            call=arr['issued']
            for j in range(1,len(NAMES)):
                dh=h[:,0].to(torch.int16)-h[:,j].to(torch.int16)
                df=(call[:,0].to(torch.int16)-call[:,j].to(torch.int16))
                gains=cnt(dh>0);losses=cnt(dh<0)
                pairs.append(dict(law=law,calibration=calibration,
                    candidate=NAMES[0],rival=NAMES[j],paired_wins=gains,paired_losses=losses,
                    paired_ties=q.n-gains-losses,hit_delta=gains-losses,
                    extra_alarms=cnt(df[~positive]),extra_inspections=cnt(df),
                    extra_false=cnt(df)-(gains-losses)))
            if law=='B' and calibration=='local':
                stats['interval']=list(resample(q,h))
    by_id={(t['law'],t['calibration'],t['arm']):t for t in summary}
    def row(name,law='B'):return by_id[(law,'local',name)]
    direct=row('direct')
    rival=min(NAMES[1:],key=lambda a:(-row(a)['correct'],row(a)['intact_alarms']))
    control=row(rival)
    gain=direct['correct']-control['correct']
    conditions=dict(alarm_A=row('direct','A')['upper95']<=.05,alarm_B=direct['upper95']<=.05,
                    fewer_or_same_alarms=direct['intact_alarms']<=control['intact_alarms'],
                    absolute_gain=gain_screen(gain,q.n),paired_lower=stats['interval'][0]>0.)
    verdict=dict(mode=q.kind,decision='toy_only' if q.smoke else ('directional_pass' if all(conditions.values()) else 'no_go'),
                 primary='direct',law='B',calibration='local B intact observations',
                 rival=rival,conditions=conditions,gain_count=gain,positive_fields=q.n,
                 delta_recall=gain/q.n,paired_interval95=stats['interval'],repetitions=q.reps,
                 interpretation='Single synthetic fit. Intact-law calibration is not zero-shot. Nominal positions supplied externally. No hardware claim.')
    fitstate=load(r/'weights.pt')
    estimates=dict(models=2,trainable_parameters_each=fitstate['parameters'],
       paired_steps=fitstate['updates'],train_fields=q.steps*q.btrain,sites_per_field=q.sites,
       positions_per_field=q.sites*M,train_positions=q.steps*q.btrain*q.sites*M,
       calibration_fields_each_law=q.n,calibration_positions_each_law=q.n*q.sites*M,
       assessment_fields_each_law=2*q.n,assessment_positions_each_law=2*q.n*q.sites*M,
       direct_training_s=sum(a['model_s'][0] for a in fitstate['train_trace']),
       completed_training_s=sum(a['model_s'][1] for a in fitstate['train_trace']),
       charged_wall_before_export_s=q.used(),
       cpu_before_export_s=q.cpu(),backend=q.a.device,simulator_and_preprocessing=q.gen.type,
       timing='Warm-or-in-sequence wall time per batch divided by fields. Excludes file I/O, generation, setup and supplied indexing.')
    numeric_table(temp,'summary.csv',summary)
    numeric_table(temp,'paired.csv',pairs)
    numeric_table(temp,'timing.csv',clocks)
    write(temp/'decision.json',verdict)
    write(temp/'costs.json',estimates)
    seal(temp,'resolutions',list(temp.iterdir()))
    temp.rename(dest)
    seal(r,'grading',[dest/'resolutions.seal.json'])
    q.progress('aggregate sealed')


def seal_all(q):
    r=q.root
    q.guard(force=True)
    checks=['training','cal-captured','cal-forecast','calibration','test-captured','test-forecast','grading']
    for split in ('cal','test'):
        evidence(q,split)
    markers={k:verify(r,k) for k in checks}
    verify(r/'aggregate','resolutions')
    q.guard(force=True)
    q.logstep('session','finished')
    receipt=dict(mode=q.kind,source_sha256=SOURCE_DIGEST,phases=markers,elapsed_s=q.used(),
                 resumes=q.resumes,initial_wall_time=q.epoch,wall_limit=q.limit,
                 scratch_bytes_before_terminal=sum(p.stat().st_size for p in r.rglob('*') if p.is_file()),
                 cpu_s=q.cpu(),status='smoke_complete' if q.smoke else 'sealed',
                 measurement_path='nominal sites supplied; 45 of 225 samples in each window; at most 1 issued site')
    write(r/'complete.json',receipt)
    done=seal(r,'complete',[r/(k+'.seal.json') for k in checks]+
              [r/'protocol.json',r/'complete.json',r/'stages.jsonl',r/'aggregate'/'resolutions.seal.json'])
    q.progress('complete.seal.json',done)
    signal.alarm(0)


def execute(q):
    sanity()
    def do(stage,fn,*args):
        q.guard(force=True)
        q.logstep(stage,'begin')
        result=fn(*args)
        q.logstep(stage,'end')
        return result
    geo=do('support_and_template_setup',Geometry,q)
    do('training',fit,q,geo)
    q.pause('fit')
    do('cal_capture',capture,q,geo,'cal')
    do('cal_inference',forecast,q,geo,'cal')
    do('thresholds',calibrated,q)
    q.pause('cal')
    do('test_capture',capture,q,geo,'test')
    do('test_inference',forecast,q,geo,'test')
    q.pause('forecast')
    do('grading',grade,q,geo)
    seal_all(q)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','mps','cuda'),required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Resume this same trusted output only after interruption')
    parser.add_argument('--smoke-pause',choices=('fit','cal','forecast'),help='Toy-only staged recovery test')
    a=parser.parse_args()
    if not __debug__:parser.error('Keep assertions enabled')
    if a.smoke_pause and not a.smoke:parser.error('Staged pause is permitted only in toy mode')
    if a.out.is_symlink():parser.error('No linked output folders')
    if not a.resume:a.out.mkdir(mode=0o700,parents=False,exist_ok=False)
    if not a.out.is_dir():parser.error('No such resume directory')
    with (a.out/'writer.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(Trial(a,a.out))


if __name__=='__main__':main()
