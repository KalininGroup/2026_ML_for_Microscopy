#!/usr/bin/env python3
"""Finite-beam discrepancy in a reduced, independently sampled public TEM design.
Fresh educational implementation of relativistic charged-particle equations for
a virtual TEM. No acquisition device, oracle, evaluation seed or trained model.
Public field convention: EDMORE, vendor/emtwin, C. T. Koch, Apache-2.0.
The simulation uses only PyTorch and the Python standard library.
"""
import argparse, csv, hashlib, itertools, json, math, os, sys, time
from pathlib import Path
START=time.monotonic()
import torch as t

F=t.float64
STOP=float('inf')
VIEW=((.85,1.),(1.,1.),(1.,1.88),(1.16,1.))
B1,B2=.3448992513856406,.0870259789845292
ELECTRON=1.602176634e-19
MASS=9.1093837015e-31
EPS=ELECTRON/(2*MASS*299792458.**2)
ETA=.001*math.sqrt(ELECTRON/(2*MASS))
AP=.035
SCREEN=1610.
def watch():
    if time.monotonic()>=STOP or Path('STOP').exists():
        raise TimeoutError('Stop condition, retained partial run')
def electrical(z):
    # Potential plus first four derivatives in mm from disclosed nominal accelerator.
    out=[4500.,0.,0.,0.,0.]
    for pos,width,amp in [(32.,1.5,-2366.968821),(38.,1.5,2366.968821)]+[(150.+50*k,8.,49250.) for k in range(6)]:
        r=(z-pos)/width
        if r>=10:out[0]+=amp
        elif r> -10:
            w=math.tanh(r);v=1-w*w
            out[0]+=amp*(1+w)/2
            out[1]+=amp*v/(2*width)
            out[2]-=amp*w*v/width**2
            out[3]+=amp*(3*w*w-1)*v/width**3
            out[4]+=4*amp*w*v*(2-3*w*w)/width**4
    return out
def electroterms(field,r2,slopes):
    u,s,h,b,c=field
    pot=u+r2*(r2*c/64-h/4)
    phi=pot*(1+EPS*pot)
    radial=-h*.5+r2*(c/16)
    axial=s-r2*(b/4)
    a=slopes*(1+2*EPS*pot)/(2*phi)
    return radial,axial,a,phi
def integrate_axis(device,fine=1):
    # Rotational symmetry before the first magnetic field. The radial launch table
    # is common to all columns, known fixed acceleration and independent of training.
    step=.10/4096
    x=t.zeros(4097,dtype=F,device=device);s=t.arange(4097,dtype=F,device=device)*step
    def kick(field,x,s):
        g,h,k,_=electroterms(field,x*x,1+s*s)
        return k*(x*g-s*h)
    for left,right,n in [(0.,17.,2),(17.,53.,360),(53.,300.,360)]:
        watch();n*=fine;h=(right-left)/n
        for i in range(n):
            b=left+h*i
            e0=electrical(b);em=electrical(b+h/2);e1=electrical(b+h)
            k1=kick(e0,x,s);s2=s+k1*(h/2)
            k2=kick(em,x+s*(h/2),s2);s3=s+k2*(h/2)
            k3=kick(em,x+s2*(h/2),s3);s4=s+k3*h
            k4=kick(e1,x+s3*h,s4)
            x=x+(s+2*(s2+s3)+s4)*(h/6)
            s=s+(k1+2*(k2+k3)+k4)*(h/6)
    return t.stack((x,s),1)
def enter(table,u):
    r=t.linalg.vector_norm(u,dim=-1)
    ix=(r*(4096/.10)).clamp(0,4096)
    a=ix.long().clamp(0,4095)
    # Centered cubic Hermite interpolation with odd continuation at the optical axis.
    v0,v1=table[a],table[a+1]
    prev=t.where((a==0)[...,None],-v1,table[(a-1).clamp_min(0)])
    after=t.where((a==4095)[...,None],2*v1-v0,table[(a+2).clamp_max(4096)])
    b=(ix-a).unsqueeze(-1)
    rs=v0+.5*b*((v1-prev)+b*(2*prev-5*v0+4*v1-after+b*(3*(v0-v1)+after-prev)))
    v=u/r.clamp_min(1.e-25).unsqueeze(-1)
    return (*((v*rs[...,:1]).unbind(-1)),*((v*rs[...,1:]).unbind(-1)))
def lens(z,center,width,peak):
    p=(z-center)/width
    k=1/(1+p*p)
    f=peak*(401/400)*(p.abs()<20.)
    base=f*(k-1/401)
    first=f*p*(k**2)/width
    axial_quad=.5*f*(1-3*p*p)*(k**3)/(width**2)
    radial_cubic=1.5*f*p*(1-p*p)*(k**4)/(width**3)
    return base,first,axial_quad,radial_cubic
def field(theta,z,early):
    z1,w1,b1,z2,w2,b2,ap,zg,g=theta
    a=lens(z,z1,w1,b1);b=lens(z,z2,w2,b2)
    if early:
        fringe=(t.tanh((z-zg+5.)*.5)-t.tanh((z-zg-5.)*.5))*(.0015*g)
        fringe=fringe*((z-zg).abs()<=21.)
        electric=electrical(z)
    else:fringe=electric=None
    return tuple(x+y for x,y in zip(a,b))+(fringe,electric)
def kick(state,field):
    x,y,u,v=state
    b,a,c,d,dip,volt=field
    radius=x*x+y*y
    along=b+c*radius;side=a+d*radius
    bx=x*side;by=y*side
    l2=1+u*u+v*v
    if volt is None:
        mag=(ETA/math.sqrt(300000*(1+EPS*300000)))*t.sqrt(l2)
        ex=ey=0.
    else:
        g,h,k,phi=electroterms(volt,radius,l2)
        ex=k*(x*g-u*h);ey=k*(y*g-v*h)
        mag=ETA*t.sqrt(l2/phi);by=by+dip
    drift=u*by-v*bx
    return ex+mag*(by-v*along+u*drift),ey+mag*(u*along-bx+v*drift)
def turn(state,slope,acc,h):
    return (state[0]+h*slope[2],state[1]+h*slope[3],state[2]+h*acc[0],state[3]+h*acc[1])
def ray(table,theta,launch,fine=1,screen=False):
    # theta columns are center mm, width mm, peak T for each lens,
    # aperture height mm, deflector height mm and gain mT per unit.
    par=theta.unsqueeze(-1).unbind(1);ap=par[6]
    state=enter(table,launch)
    segments=[(300.,375.,150,True),(375.,480.,70,True),(480.,590.,220,False),
              (590.,ap,140,False)]
    if screen:segments.extend([(ap,714.,72,False),(714.,864.,60,False)])
    for j,(lo,hi,n,early) in enumerate(segments):
        watch()
        n*=fine;h=(hi-lo)/n;prev=field(par,lo,early)
        for i in range(n):
            mid=field(par,lo+h*(i+.5),early);right=field(par,lo+h*(i+1),early)
            k1=kick(state,prev);s2=turn(state,state,k1,h*.5)
            k2=kick(s2,mid);s3=turn(state,s2,k2,h*.5)
            k3=kick(s3,mid);s4=turn(state,s3,k3,h)
            k4=kick(s4,right)
            state=(state[0]+(h/6)*(state[2]+2*(s2[2]+s3[2])+s4[2]),
                   state[1]+(h/6)*(state[3]+2*(s2[3]+s3[3])+s4[3]),
                   state[2]+(h/6)*(k1[0]+2*(k2[0]+k3[0])+k4[0]),
                   state[3]+(h/6)*(k1[1]+2*(k2[1]+k3[1])+k4[1]))
            prev=right
        if j==3:landing=t.stack(state[:2],-1)
    if not screen:return landing
    return landing,t.stack([state[i]+(SCREEN-864.)*state[i+2] for i in range(2)],-1)
def four(q):
    s=t.tensor(VIEW,dtype=F,device=q.device)
    y=q[:,None].expand(-1,4,-1).clone()
    y[...,2]*=s[None,:,0];y[...,5]*=s[None,:,1]
    return y.reshape(-1,q.shape[1])
def solve2(m,b):
    a=m[...,0,0];u=m[...,0,1];v=m[...,1,0];d=m[...,1,1];det=a*d-u*v
    denom=t.where(det.abs()>.0001,det,t.ones_like(det))
    x,y=b.unbind(-1)
    return t.stack([d*x-u*y,a*y-v*x],-1)/denom[...,None],det
def length(x):return t.linalg.vector_norm(x,dim=-1)
def local(table,p,center,h=3.e-7,fine=1,screen=False):
    deltas=p.new_tensor([[0.,0.],[h,0.],[-h,0.],[0.,h],[0.,-h]])
    paths=(center[...,None,:]+deltas).reshape(len(p),-1,2)
    if screen:
        a,y=ray(table,p,paths,fine,True);y=y.reshape(len(p),-1,5,2)[:,:,0]
    else:
        a=ray(table,p,paths,fine);y=None
    r=a.reshape(len(p),-1,5,2)
    J=t.stack([r[:,:,1]-r[:,:,2],r[:,:,3]-r[:,:,4]],-1)/(2*h)
    return r[:,:,0],J,y
def pupil_grid(p):
    arr=[[0.,0.]]
    for r in [math.sqrt((1-1/math.sqrt(3))/2),math.sqrt((1+1/math.sqrt(3))/2)]:
        for i in range(6):arr.append([AP*r*math.cos(math.pi*i/3),AP*r*math.sin(math.pi*i/3)])
    return p.new_tensor(arr)
def sync(device):
    if str(device).startswith('cuda'):t.cuda.synchronize()
    if str(device)=='mps':t.mps.synchronize()
def clock(device='cpu'):
    sync(device)
    return time.perf_counter()

def optics(table,p,fine=1,initial=0.,angle=None,chief_only=False):
    tic=clock(p.device)
    center=t.zeros((len(p),1,2),device=p.device,dtype=F)
    center[...,0]=initial
    stable=t.ones(len(p),dtype=t.bool,device=p.device)
    for i in range(6):
        landing,J,_=local(table,p,center,3.e-6 if i==0 else 3.e-7,fine)
        delta,det=solve2(J,landing)
        center=center-delta
        if i==0:first=center.clone()
        stable&=(length(center)<.09999).all(1)&(det.abs()>1.e-4).all(1)
        center=t.nan_to_num(center).clamp(-.10,.10)
    axis,chief=ray(table,p,center,fine,screen=True)
    stable&=(length(axis)<1.e-5).all(1)&t.isfinite(chief).all((1,2))
    chief_ok=stable.clone()
    if chief_only:
        primary=t.where(chief_ok[:,None],chief[:,0],t.zeros_like(chief[:,0]))
        return dict(chief=primary,chief_ok=chief_ok),(clock(p.device)-tic,0.)
    mid=clock(p.device)
    nodes=pupil_grid(p)
    step,_=solve2(J,nodes[None,:,:]);guess=center+step
    stable&=(length(guess)<.09999).all(1)
    hit,J2,_=local(table,p,guess,fine=fine)
    change,parity=solve2(J2,hit-nodes)
    corrected=guess-change
    stable&=(length(corrected)<.09999).all(1)&(parity.abs()>1.e-4).all(1)
    corrected=t.nan_to_num(corrected).clamp(-.10,.10)
    err,J3,where=local(table,p,corrected,fine=fine,screen=True)
    _,det=solve2(J3,err-nodes)
    closure=length(err-nodes).max(1).values
    stable&=(closure<1.e-5)&(det.abs()>1.e-4).all(1)&(det[:,1:]*det[:,:1]>0).all(1)
    stable&=t.isfinite(where).all((1,2))&(parity*det>0).all(1)
    where=t.nan_to_num(where).clamp(-1e4,1e4)
    w=1/t.nan_to_num(det[:,1:],nan=1.).abs().clamp_min(1.e-4)
    area=w.mean(1)*95.**2
    weights=w/w.sum(1,keepdim=True).clamp_min(1.e-25)
    points=where[:,1:]
    finite=(weights[...,None]*points).sum(1)
    rms=(weights*length(points-finite[:,None])**2).sum(1).sqrt()
    detector_xy=points if angle is None else rotate(points,angle)
    inframe=(detector_xy.abs()<28.672).all(-1)
    kept=weights*inframe
    fraction=kept.sum(1)
    kept=kept/fraction[:,None].clamp_min(1.e-25)
    observed=(kept[...,None]*points).sum(1)
    visible_rms=(kept*length(points-observed[:,None])**2).sum(1).sqrt()
    elapsed=clock(p.device)
    values=dict(mean=finite,rms=rms,visible_rms=visible_rms,visible=observed,
                closure=closure,stable=stable,exposure_ratio=area,detected_fraction=fraction)
    values={k:t.where(stable[:,None] if v.ndim==2 else stable,v,t.zeros_like(v)) if k!='stable' else v for k,v in values.items()}
    values['chief']=t.where(chief_ok[:,None],chief[:,0],t.zeros_like(chief[:,0]))
    values['chief_ok']=chief_ok
    return values,(mid-tic,elapsed-mid)

def reference(device):
    q=t.tensor([[537.8,8.,B1,634.5,8.,B2,656.94,337.7,.10]],dtype=F,device=device)
    return four(q)

# Campaign information and data flow. All cohorts are generated from independent streams.
DOMAIN='public-tem-continuous-v1'
PRIMARY='mlp_2048'
METHODS=('constant','distance','full','quadratic','rbf','mlp')
SIZES=(32,256,2048)
EVAL=('nominal','disturbed')
def seed(name):
    return int(hashlib.sha256((DOMAIN+'/'+name).encode()).hexdigest()[:15],16)
def rng(name):return t.Generator(device='cpu').manual_seed(seed(name))
def save(p,obj):
    with p.open('x') as f:json.dump(obj,f,allow_nan=False,indent=1)
def dump_csv(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def arrays(path,obj):
    # Portable, non-executable array format. All numeric data are JSON, never pickle.
    import gzip
    with gzip.open(path,'xt',encoding='utf-8',compresslevel=2) as f:
        json.dump({k:v.detach().cpu().tolist() for k,v in obj.items()},f,allow_nan=False,separators=(',',':'))
def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
        return h.hexdigest()
def seal(root,name,files):
    with (root/name).open('x') as f:
        for q in sorted(files):print(digest(q),q.name,file=f,sep='  ')
    return digest(root/name)
def progress(root,msg):
    watch();elapsed=round(time.monotonic()-START,3)
    print('stage',msg,'seconds',elapsed,flush=True)
    with (root/'usage.txt').open('a') as f:print(msg,elapsed,file=f)
    if sum(k.stat().st_size for k in root.iterdir() if k.is_file())>485_000_000:
        raise RuntimeError('budget exceeded')
def trunc(n,g):
    a=t.randn((n,),generator=g,dtype=F)
    while bool((a.abs()>2.5).any()):
        m=a.abs()>2.5
        a[m]=t.randn((int(m.sum()),),generator=g,dtype=F)
    return a
def configure(n,law):
    g=rng(law+'/parameters')
    z=[trunc(n,g) for _ in range(12)]
    a=t.stack([537.8+2*z[0],8+1.2*z[1],B1*(1+.05*z[2])*(1+.002*z[3].abs()),
               634.5+2*z[4],8+1.2*z[5],B2*(1+.05*z[6])*(1+.002*z[7].abs()),
               656.94+2*z[8],337.7+2*z[9],.1+.01*z[10]],1)
    angle=t.deg2rad(5*z[11])
    level=.05 if law=='disturbed' else .01
    scales=a.new_tensor([2.,1.2,.05*B1,2.,1.2,.05*B2,2.])
    approximate=a[:,:7]+level*scales*t.randn((n,7),generator=rng(law+'/external'),dtype=F)
    return a,angle,approximate

def bank(table,settings,angle=None,chief_only=False):
    device=table.device
    rows=[];timers=[0.,0.]
    offset=0
    for batch in settings.split(96 if str(device)=='cpu' else 512):
        watch()
        orient=None if angle is None else angle[offset:offset+len(batch)].to(device).repeat_interleave(4)
        out,tick=optics(table,four(batch.to(device)),angle=orient,chief_only=chief_only)
        offset+=len(batch)
        rows.append({k:v.cpu().reshape(len(batch),4,*v.shape[1:]) for k,v in out.items()})
        timers=[a+b for a,b in zip(timers,tick)]
    return {k:t.cat([r[k] for r in rows]) for k in rows[0]},timers

def rotate(xy,a):
    x,y=xy.unbind(-1);c=a.cos()[:,None];s=a.sin()[:,None]
    return t.stack([x*c-y*s,x*s+y*c],-1)
def observe(trace,angle,law):
    # Direct-electron continuous camera moments. The true expectation is never emitted.
    n=len(angle)
    gen=rng(law+'/measurement')
    expected=trace['exposure_ratio']*(1.e-9*.00013/ELECTRON)
    valid=trace['stable']&t.isfinite(expected)&(expected>1)&(expected<=1.e12)
    emitted=t.where(valid,expected,t.zeros_like(expected))
    detected=t.poisson(emitted*trace['detected_fraction'].clamp(0,1),generator=gen)
    root=detected.clamp_min(1.).sqrt()
    raw_r=trace['visible_rms']
    m=rotate(trace['visible'],angle)
    m=m+(raw_r/root/math.sqrt(2.))[...,None]*t.randn((n,4,2),generator=gen,dtype=F)
    if law=='disturbed':
        az=t.rand((n,),generator=gen,dtype=F)*(2*math.pi)
        m=m+.24*.056*t.stack([az.cos(),az.sin()],1)[:,None,:]
    r=raw_r*(1+t.randn((n,4),generator=gen,dtype=F)/(root*math.sqrt(12.)))
    m=t.where((detected>0)[...,None],m,t.zeros_like(m))
    r=t.where(detected>0,r.clamp_min(0.),t.zeros_like(r))
    return {'m':m,'r':r,'detected':detected}
def admit(packet):
    m=packet['m'];r=packet['r'];c=packet['detected']
    return (c>=1000)&(m.abs().max(2).values+2*r<28.672)&(length(m)>.03)
def radial(packet,truth):
    m=packet['m']
    return ((truth['chief']-m)*m).sum(2)/length(m).clamp_min(1.e-9)
def source(table,law,n):
    true,angle,external=configure(n,law)
    traces,cost=bank(table,true,angle)
    packet=observe(traces,angle,law)
    secret=dict(physical=true,angle=angle,chief=rotate(traces['chief'],angle),mean=rotate(traces['mean'],angle),
               usable_physics=traces['stable'],closure=traces['closure'],fraction=traces['detected_fraction'])
    return packet,secret,external,cost

def xdata(packet):
    return t.stack([length(packet['m'])/20.,packet['r']],-1)
def basis(name,x,mu,sd):
    z=(x-mu)/sd
    out=[t.ones_like(z[...,0])]
    if name=='distance':out.append(x[...,0])
    if name=='full':out.extend(x.unbind(-1))
    if name in ('quadratic','rbf'):
        v,r=z.unbind(-1);out.extend([v,r])
        if name=='quadratic':out.extend([v*v,v*r,r*r])
        else:out.extend([(-((v-a)**2+(r-b)**2)/2).exp() for a,b in itertools.product((-1.,0.,1.),repeat=2)])
    return t.stack(out,-1)
def linear(name,x,y,ok,mu,sd):
    a=basis(name,x,mu,sd)
    coefs=[]
    for view in range(4):
        keep=ok[:,view];Z=a[keep,view,:];b=y[keep,view]
        penalty=t.eye(Z.shape[1],dtype=F)*.01;penalty[0,0]=0
        coefs.append(t.linalg.solve(Z.T@Z+penalty,Z.T@b))
    return t.stack(coefs)
def neural_data(x,mu,sd):
    slots=t.eye(4,dtype=F).expand(len(x),4,4)
    return t.cat([(x-mu)/sd,slots],2)
def train(x,y,mask,device,steps):
    # Initialization uses CPU state exclusively, so the same seeds name all backends.
    n=len(x);count=mask.sum(0)
    initial=time.perf_counter()
    if int(count.min())<4:raise RuntimeError('insufficient supported training views')
    mu=(x*mask[:,:,None]).sum(0)/count[:,None]
    sd=(((x-mu)**2*mask[:,:,None]).sum(0)/count[:,None]).sqrt().clamp_min(1.e-8)
    ym=(y*mask).sum(0)/count
    ys=(((y-ym)**2*mask).sum(0)/count).sqrt().clamp_min(1.e-7)
    spec=dict(n=n,view_rows=count.tolist(),feature_mean=mu.tolist(),feature_sd=sd.tolist(),
          target_mean_mm=ym.tolist(),target_sd_mm=ys.tolist(),coefficients={},supported_ranges=[])
    for j in range(4):
        keep=x[mask[:,j],j,:]
        spec['supported_ranges'].append([keep.min(0).values.tolist(),keep.max(0).values.tolist()])
    normalization=time.perf_counter()-initial
    costs={}
    for name in METHODS[:-1]:
        b=clock();co=linear(name,x,y,mask,mu,sd)
        assert t.isfinite(co).all()
        spec['coefficients'][name]=co.tolist();costs[name]=clock()-b+normalization
    begin=clock(device)
    z=neural_data(x,mu,sd)[mask].float().to(device)
    target=((y-ym)/ys)[mask].float().to(device)
    t.manual_seed(seed('network-fixed-start'))
    net=t.nn.Sequential(t.nn.Linear(6,32),t.nn.SiLU(),t.nn.Linear(32,32),t.nn.SiLU(),t.nn.Linear(32,1)).to(device)
    opt=t.optim.AdamW(net.parameters(),lr=.004,weight_decay=.0001,foreach=False)
    for epoch in range(steps):
        if epoch%40==0:watch()
        opt.zero_grad(set_to_none=True)
        pred=net(z).flatten()
        diff=pred-target
        loss=(t.sqrt(1.+diff**2)-1.).mean()
        loss.backward();opt.step()
    with t.no_grad():
        pred=net(z).flatten().cpu().double()
        params=[v.detach().cpu().tolist() for v in net.parameters()]
    spec['network']=params
    test=apply('mlp',x,spec)
    back=((test-ym)/ys)[mask]
    if not bool(t.isfinite(pred).all()) or (back-pred).abs().max().item()>.005:
        raise ArithmeticError('network export mismatch')
    spec['verified_standardized_export_maxerr']=float((back-pred).abs().max())
    costs['mlp']=clock(device)-begin+normalization
    return spec,costs
def apply(name,x,spec):
    def ten(z):return t.tensor(z,dtype=F)
    mu=ten(spec['feature_mean']);sd=ten(spec['feature_sd'])
    if name!='mlp':
        Z=basis(name,x,mu,sd)
        return (Z*ten(spec['coefficients'][name])).sum(-1)
    f=neural_data(x,mu,sd);a,b,c,d,e,g=map(ten,spec['network'])
    f=t.nn.functional.silu(f@a.T+b)
    f=t.nn.functional.silu(f@c.T+d)
    return (f@e.T+g).squeeze(-1)*ten(spec['target_sd_mm'])+ten(spec['target_mean_mm'])

ZN=(-2.5,0.,2.5)
GN=(-2.5,-1.25,0.,1.25,2.5)
PROBE=(.55,-.45)
def interp(x,knots):
    cols=[]
    for k in knots:
        term=t.ones_like(x)
        for y in knots:
            if y!=k:term=term*((x-y)/(k-y))
        cols.append(term)
    return t.stack(cols,-1)
def evaluate(values,b):
    # values [col,15,4] radii. Candidate b [col,n,2], both coordinates in prior units.
    u=interp(b[...,0],ZN);v=interp(b[...,1],GN)
    A=(u[...,None]*v[...,None,:]).reshape(*b.shape[:2],len(ZN)*len(GN))
    return t.bmm(A,values)
def ref_grid(table,cal,init_cost,reverse):
    n=len(cal)
    knots=t.tensor(list(itertools.product(ZN,GN)),dtype=F)
    gun=knots*knots.new_tensor([2.,.01])+knots.new_tensor([337.7,.1])
    work=t.cat((cal[:,None].expand(n,len(knots),7),gun[None].expand(n,-1,2)),2)
    def run_grid(short):
        start=clock(table.device)
        model,_=bank(table,work.reshape(-1,9),chief_only=short)
        label='chief' if short else 'mean'
        quality='chief_ok' if short else 'stable'
        response=length(model[label]).reshape(n,len(knots),4)
        active=model[quality].reshape(n,len(knots),4).all(1)
        elapsed=clock(table.device)-start
        return model,response,active,elapsed
    # Directly time two complete independent routes on the very same external inputs.
    paths={flag:run_grid(flag) for flag in ((False,True) if reverse else (True,False))}
    cheap,chief,central_valid,tc=paths[True]
    complete,physical,pupil_valid,tp=paths[False]
    assert t.equal(cheap['chief_ok'],complete['chief_ok'])
    assert t.allclose(cheap['chief'],complete['chief'],atol=1.e-9,rtol=1.e-9)
    p=dict(chief=chief,mean=physical,supports=central_valid,pupil_support=pupil_valid)
    pricing=[tc+init_cost,tp+init_cost]
    extra=cal.new_tensor([337.7+2*PROBE[0],.1+.01*PROBE[1]])
    test,probe_time=bank(table,t.cat((cal,extra[None].expand(n,-1)),1))
    audit={}
    for name in ('chief','mean'):
        exact=length(test[name])
        y=evaluate(p[name],cal.new_tensor(PROBE)[None,None].expand(n,1,2))[:,0]
        ok=p['supports']&test['chief_ok'] if name=='chief' else p['pupil_support']&test['stable']
        audit[name]=(abs(y-exact)*1000)[ok]
    audit['probe_valid']=test['stable']
    audit['grid_invalid']=~p['pupil_support']
    audit['probe_seconds']=t.tensor(probe_time,dtype=F)
    return p,audit,pricing
def search(packet,grid,name,model=None):
    n=len(packet['r']);mask=admit(packet)&grid['pupil_support' if name=='pupil' else 'supports']
    a=mask.sum(1)>=2
    field=grid['mean'] if name=='pupil' else grid['chief']
    observed=length(packet['m'])
    if model is None:adjust=t.zeros_like(observed)
    else:adjust=apply(name,xdata(packet),model)
    sigma=(.001**2+packet['r']**2/(2*packet['detected'].clamp_min(1.))).sqrt()
    def test(x):
        e=(evaluate(field,x)-observed[:,None]-adjust[:,None])/sigma[:,None]
        return (2*(t.sqrt(1+e*e)-1)*mask[:,None]).sum(-1)+(x*x).sum(-1)
    # Identical two-parameter coarse search, then three bounded local grids.
    center=t.zeros((n,2),dtype=F)
    for radius,num in ((2.5,33),(.15625,9),(.0390625,9),(.009765625,9)):
        lin=t.linspace(-radius,radius,num,dtype=F)
        batch=(center[:,None]+t.cartesian_prod(lin,lin)[None]).clamp(-2.5,2.5)
        choice=t.argmin(test(batch),dim=1);center=batch[t.arange(n),choice]
    if name=='prior':
        center.zero_()
        # Pure midpoint always returns its reference, never a precision endorsement.
        a=t.ones_like(a)
    center[~a]=0.
    h=.001
    perturb=t.tensor([[h,0.],[-h,0.],[0.,h],[0.,-h]],dtype=F)
    f=evaluate(field,center[:,None]+perturb[None])
    J=t.stack([f[:,0]-f[:,1],f[:,2]-f[:,3]],-1)/(2*h)
    strength=t.linalg.svdvals(J*mask[:,:,None]/sigma[:,:,None])[:,-1]
    edge=(abs(center)>=2.5-1e-10).any(1)
    return dict(point=center,failed=~a,boundary=edge,sensitivity=strength,
                issue=a&(~edge)&(strength>=1)&(name!='prior'),correction=adjust)
def policies(sizes):
    return [('prior',None),('chief',None),('pupil',None)]+[(k,n) for n in sizes for k in METHODS]
def key(k,n):return k if n is None else k+'_'+str(n)
def forecast(packet,grid,models,sizes):
    predictions={};times={}
    # Exempt the first unattributed library warm-up from timings only.
    search(packet,grid,'chief')
    for mode,n in policies(sizes):
        watch()
        name=key(mode,n);b=clock()
        pred=search(packet,grid,mode,models[n] if n is not None else None)
        times[name]=clock()-b
        predictions[name]=pred
    return predictions,times

def measurable(packet):
    assert set(packet)=={'m','r','detected'}
    return all(bool(t.isfinite(x).all()) for x in packet.values())
def stats(law,packet,hidden,forecasts,clocks,common,training,sizes):
    true=hidden['physical'][:,7:9];n=len(true)
    pars=(true-true.new_tensor([337.7,.1]))/true.new_tensor([2.,.01])
    radial_target=radial(packet,hidden)
    observed=admit(packet)
    metrics={};losses={}
    for tag,v in forecasts.items():
        errs=abs((pars-v['point'])*pars.new_tensor([2.,.01]))
        z=errs[:,0];gain=errs[:,1];losses[tag]=z
        issued=v['issue']
        residual=(v['correction']-radial_target).abs()*1000
        if tag in ('prior','pupil'):
            radial_mae=None
        else:
            enough=observed.any(1)
            by=(residual*observed).sum(1)/observed.sum(1).clamp_min(1)
            radial_mae=float(by[enough].mean()) if enough.any() else None
        h=t.quantile(z,t.tensor([.5,.95],dtype=F))
        latency=0. if tag=='prior' else common[1 if tag=='pupil' else 0]+clocks[tag]
        metrics[tag]=dict(population=law,arm=tag,n=n,mae_mm=float(z.mean()),median_mm=float(h[0]),p95_mm=float(h[1]),
           worst_mm=float(z.max()),above2=int((z>2).sum()),above5=int((z>5).sum()),gain_mae_mT=float(gain.mean()),
           radial_mae_um=radial_mae,algorithm_failure=int(v['failed'].sum()),boundary=int(v['boundary'].sum()),
           weak=int((v['sensitivity']<1.).sum()),issued=int(issued.sum()),withheld=n-int(issued.sum()),
           issued_mae_mm=float(z[issued].mean()) if issued.any() else None,
           issued_above2=int((issued&(z>2)).sum()),issued_above5=int((issued&(z>5)).sum()),
           shots=n*4,virtual_exposure_us=520*n,external_calibrations=n,
           operationally_required_reads=0 if tag=='prior' else n*4,
           software_seconds=latency,postprocess_seconds=clocks[tag],training_seconds=training.get(tag,0.))
    names=sorted(losses)
    focus=key('mlp',sizes[-1])
    masks=[a for a in names if not a.startswith('mlp_')]
    best=min(masks,key=lambda a:(metrics[a]['mae_mm'],a))
    m=t.stack([losses[a] for a in names],dim=1)
    rep=10000 if sizes[-1]==2048 else 80
    ids=t.randint(n,(rep,n),generator=rng('bootstrap/'+law))
    # Identity-preserving draws across all arms.
    means=t.cat([m[s].mean(1) for s in ids.split(250)])
    u=metrics[focus]
    def contrast(name):
        if name=='best_non_neural':
            rival=best
            score=means[:,[names.index(k) for k in masks]].min(1).values
        else:
            rival=name;score=means[:,names.index(name)]
        rr=metrics[rival];delta=losses[rival]-losses[focus]
        diff=score-means[:,names.index(focus)]
        q=t.quantile(diff,t.tensor([.025,.975],dtype=F))
        return dict(population=law,against=name,selected=rival,neural=focus,saved_mm=float(delta.mean()),
                fractional_gain=float(delta.mean())/max(rr['mae_mm'],1.e-12),lower=float(q[0]),upper=float(q[1]),
                improved=int((delta>1e-10).sum()),tied=int((delta.abs()<=1e-10).sum()),worse=int((delta< -1e-10).sum()))
    contrasts=[contrast(k) for k in ['best_non_neural']+names if k!=focus]
    z=contrasts[0];size=next(q for q in contrasts if q['against']==key('mlp',sizes[0]))
    physical=next(q for q in contrasts if q['against']=='pupil')
    def safe(target):
        return (u['above2']<=metrics[target]['above2'] and
            u['algorithm_failure']<=metrics[target]['algorithm_failure'])
    def price(tag):
        return metrics[tag]['software_seconds']
    latency_saved=price('pupil')-price(focus)
    # Deployment amortization pays for all measured development generation, export and training for this network.
    setup=training.get('all_development',0.)+training.get(focus,0.)
    break_even=1+math.floor(n*setup/latency_saved) if latency_saved>0 else None
    margin=.8*price('pupil')-price(focus)
    twenty=math.ceil(n*setup/margin) if margin>0 else None
    checks=dict(learning_effect=z['saved_mm']>=.05 and z['fractional_gain']>=.10 and z['lower']>0 and safe(best),
                learning_size=size['saved_mm']>=.05 and size['lower']>0 and safe(size['selected']),
                numerical_efficiency=physical['saved_mm']>-.02 and physical['lower']>-.05 and safe('pupil')
                    and latency_saved>=.20*price('pupil'),
                issue_screen=u['issued']>=n*.5)
    return list(metrics.values()),contrasts,dict(tests=checks,strongest=best,amortization_queries=break_even,
            mlp_development_s=setup,seconds_saved_vs_pupil=latency_saved,queries_to_amortized_twenty_percent=twenty)
def audit_law(law,packet,hidden,audit):
    n=len(packet['m']);mask=admit(packet);stable=hidden['usable_physics']
    values=dict(columns=n,generated_reads=n*4,stable=int(stable.sum()),missing=int((packet['detected']==0).sum()),
          nonzero_clipping=int((stable&(hidden['fraction']<1.-1.e-10)).sum()),accepted_reads=int(mask.sum()),
          accepted_pairs_or_more=int((mask.sum(1)>=2).sum()),detected_charge=int(packet['detected'].sum()),
          invalid_grid_rows=int(audit['grid_invalid'].sum()),invalid_probes=int((~audit['probe_valid']).sum()),
          closure_stable_um=float(hidden['closure'][stable].max()*1000) if stable.any() else None)
    valid=(values['stable']>=.95*n*4 and values['accepted_pairs_or_more']>=.9*n)
    for k in ('chief','mean'):
        y=audit[k];values[k+'_probe_n']=len(y)
        p95=float(t.quantile(y,.95)) if len(y) else None
        values[k+'_probe_p95_um']=p95
        valid=valid and len(y)>=.90*n*4 and p95<=.20
    values['optics_pass']=bool(valid)
    return values
def smoke(device,out):
    # Deterministic invented readouts only. No optical simulation, historical cases or real study stream.
    g=t.arange(32,dtype=F)[:,None]
    v=t.arange(4,dtype=F)[None,:]
    radius=.15+.017*t.sin(g+v);r=.1+.04*t.cos(g-v)
    xy=t.stack([radius,t.zeros_like(radius)],-1)
    packet=dict(m=xy,r=r,detected=t.full_like(r,50000.))
    true=dict(physical=t.cat([t.ones((32,7),dtype=F),337.7+g*.02,.1+g*.00001],1),
              chief=xy*1.01,usable_physics=t.ones_like(r,dtype=t.bool),closure=r*0,fraction=t.ones_like(r))
    levels=(8,16,32);models={};f=xdata(packet);resid=radial(packet,true)
    assert measurable(packet) and admit(packet).all() and t.allclose(resid,.01*radius)
    for n in levels:
        models[n],_=train(f[:n],resid[:n],admit(packet)[:n],device,4)
    grid={}
    a=t.tensor(list(itertools.product(ZN,GN)),dtype=F)
    for name,bias in [('chief',.001),('mean',0.)]:
        grid[name]=radius[:,None]+bias+a[None,:,0,None]*.002+a[None,:,1,None]*t.tensor([-.01,-.004,.006,.013],dtype=F)
        assert t.allclose(evaluate(grid[name],a[None].expand(32,-1,-1)),grid[name],atol=1.e-10)
    grid['supports']=t.ones_like(radius,dtype=t.bool)
    grid['supports'][0]=False
    grid['pupil_support']=grid['supports'].clone()
    preds,times=forecast(packet,grid,models,levels)
    assert all(p['failed'][0] and not p['issue'][0] for k,p in preds.items() if k!='prior')
    assert not preds['prior']['failed'].any() and not preds['prior']['issue'].any()
    rows,comp,_=stats('toy',packet,true,preds,times,(.01,.02),{},levels)
    assert len(rows)==len(comp)==21 and all(q['n']==32 for q in rows)
    assert all(x['improved']+x['worse']+x['tied']==32 for x in comp)
    check=t.tensor([[[[3.,2.],[1.,4.]]]],dtype=F);rhs=t.tensor([[[8.,7.]]],dtype=F)
    solution,_=solve2(check,rhs)
    assert t.allclose(solution,t.tensor([[[1.8,1.3]]],dtype=F))
    save(out/'smoke.json',dict(test='dummy-only',compute=device,models=len(rows),ok=True))
    print('PASS artificial sensor, training, export, holdouts, interpolation, refusal and aggregate checks.')

def read_arrays(p):
    import gzip
    with gzip.open(p,'rt',encoding='utf-8') as f:
        k=json.load(f)
    return {name:t.tensor(x,dtype=t.bool if name=='usable_physics' else F) for name,x in k.items()}
def single_cohort(root,law,n,table,init_time,models):
    # Neither the test response grid nor the regressor receives target parameters.
    packet,truth,cal,optical=source(table,law,n)
    assert measurable(packet)
    arrays(root/(law+'-truth.json.gz'),truth)
    del truth
    arrays(root/(law+'-packet.json.gz'),dict(**packet,external=cal))
    grid,checkpoints,tariff=ref_grid(table,cal,init_time,law=='disturbed')
    arrays(root/(law+'-grid.json.gz'),grid)
    arrays(root/(law+'-probe.json.gz'),checkpoints)
    proposals,overhead=forecast(packet,grid,models,SIZES)
    arrays(root/(law+'-outputs.json.gz'),{k+'.'+j:v for k,d in proposals.items() for j,v in d.items()})
    save(root/(law+'-clock.json'),dict(data=optical,reference=tariff,inverse=overhead))
    return packet,checkpoints,proposals,overhead,tariff
def frozen(root,manifest):
    for line in (root/manifest).read_text().splitlines():
        h,k=line.split('  ',1)
        p=root/k
        if p.parent!=root or digest(p)!=h:raise ValueError('hash mismatch')
def run(root,device):
    compute='cuda' if device=='cuda' else 'cpu'
    t.set_num_threads(1);t.set_num_interop_threads(1)
    if device=='cuda':
        t.backends.cuda.matmul.allow_tf32=False
        t.backends.cudnn.benchmark=False
    contract=dict(version=DOMAIN,program_sha256=digest(Path(__file__)),device=device,optics=compute,
         torch_version=str(t.__version__),float64_optics=True,cpu_threads=t.get_num_threads(),N_train=SIZES[-1],
         N_primary=128,N_disturbed=128,regularization=.01,epochs=320,shots_per_instrument=4)
    if device=='cuda':contract['cuda_device']=str(t.cuda.get_device_name())
    save(root/'contract.json',contract)
    progress(root,'nominal-accuracy')
    now=clock(compute);table=integrate_axis(compute);init_time=clock(compute)-now
    nominal,_=optics(table,reference(compute))
    finer,_=optics(integrate_axis('cpu',2),reference('cpu'),fine=2)
    lim={}
    for k in ['chief','mean','rms']:
        a=nominal[k].cpu();b=finer[k]
        lim[k]=float((length(a-b) if k!='rms' else abs(a-b)).max()*1000)
    if max(lim.values())>.1 or not bool(nominal['stable'].all() and finer['stable'].all()):
        raise ArithmeticError('optical convergence missing')
    save(root/'anchor.json',dict(delta_um=lim,table_seconds=init_time,
          coarse={k:v.cpu().tolist() for k,v in nominal.items()},fine={k:v.tolist() for k,v in finer.items()}))
    progress(root,'generate-training')
    begin=clock(compute)
    packet,truth,_,timed=source(table,'training',SIZES[-1])
    assert measurable(packet)
    x=xdata(packet);y=radial(packet,truth);ok=admit(packet)
    costs={'all_development':clock(compute)-begin+init_time}
    arrays(root/'training-input.json.gz',packet);arrays(root/'training-truth.json.gz',truth)
    save(root/'training-ledger.json',dict(training_numeric_s=timed,
            stable=int(truth['usable_physics'].sum()),used=int(ok.sum()),total=int(ok.numel()),
            charge=int(packet['detected'].sum()),shots=4*SIZES[-1]))
    del packet,truth
    models={}
    for n in SIZES:
        progress(root,'fit-'+str(n))
        weights,c=train(x[:n],y[:n],ok[:n],device,320)
        save(root/(str(n)+'-coefficients.json'),weights)
        models[n]=json.loads((root/(str(n)+'-coefficients.json')).read_text())
        costs.update({key(name,n):value for name,value in c.items()})
    save(root/'training-cost.json',costs)
    seal(root,'model.sha256',[p for p in root.iterdir() if p.name!='usage.txt'])
    del x,y,ok
    batches={}
    for law in EVAL:
        frozen(root,'model.sha256')
        progress(root,'observe-forecast-'+law)
        batches[law]=single_cohort(root,law,128,table,init_time,models)
    progress(root,'seal-all-forecasts')
    seal(root,'predictions.sha256',[p for p in root.iterdir() if p.name!='usage.txt'])
    frozen(root,'predictions.sha256')
    results=[];comparisons=[];decision={}
    for law in EVAL:
        watch()
        packet,probes,answers,timers,tariff=batches[law]
        hidden=read_arrays(root/(law+'-truth.json.gz'))
        audit=audit_law(law,packet,hidden,probes)
        rows,contrasts,verdict=stats(law,packet,hidden,answers,timers,tariff,costs,SIZES)
        verdict['integrity']=audit
        verdict['learned_pass']=all([audit['optics_pass'],verdict['tests']['issue_screen'],verdict['tests']['learning_effect']])
        verdict['efficiency_pass']=all([audit['optics_pass'],verdict['tests']['issue_screen'],verdict['tests']['numerical_efficiency']])
        decision[law]=verdict
        results.extend(rows);comparisons.extend(contrasts)
    decision['primary']=decision['nominal']['learned_pass']
    decision['neural_size']=all([decision['nominal']['tests']['learning_size'],
         decision['nominal']['integrity']['optics_pass'],decision['nominal']['tests']['issue_screen']])
    decision['transfer']='No official support or score. Centered-chief target differs from a linearized launch. No substitution.'
    decision['efficiency_both_laws']=all(decision[k]['efficiency_pass'] for k in EVAL)
    decision['sizing_both_laws']=all(decision[k]['tests']['learning_size'] and decision[k]['integrity']['optics_pass']
                                      and decision[k]['tests']['issue_screen'] for k in EVAL)
    dump_csv(root/'summary.csv',results);dump_csv(root/'contrasts.csv',comparisons)
    save(root/'decision.json',decision)
    progress(root,'complete')
    save(root/'run-cost.json',dict(elapsed_seconds=time.monotonic()-START,cpu_seconds=time.process_time(),
                                   actual_virtual_observations=(SIZES[-1]+256)*4,simulated_s=(SIZES[-1]+256)*4*.00013))
    final=seal(root,'complete.sha256',[p for p in root.iterdir() if p.name in
       ('predictions.sha256','summary.csv','contrasts.csv','decision.json','run-cost.json','usage.txt')])
    print('COMPLETE',final,flush=True)

def main():
    global STOP
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda','mps'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    a=parser.parse_args()
    if not __debug__:parser.error('Assertions must be enabled')
    if (a.device=='mps' and not t.backends.mps.is_available()) or (a.device=='cuda' and not t.cuda.is_available()):
        parser.error('Requested accelerator unavailable')
    os.umask(0o077)
    if a.out.is_symlink():parser.error('No symlink output')
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):parser.error('Output must be empty')
    STOP=START+(500 if a.device=='cuda' else 920)
    if a.smoke:
        t.set_num_threads(1);t.set_num_interop_threads(1)
        return smoke(a.device,a.out)
    return run(a.out,a.device)
if __name__=='__main__':main()
