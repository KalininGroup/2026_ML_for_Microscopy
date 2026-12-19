"""Profile one extra Gaussian width at a time without consulting unobserved columns."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'crossview'))
from geometry import *
from profile import fit,columns,fit_maps_multi
from analyze_real import folds
from chreal.engine import decode
from chreal.panels import PANELS
from chreal.realfit import CONFIG
import argparse
from types import SimpleNamespace
import copy
from functools import lru_cache

WIDTH=[0.,1.,2.,4.,6.,8.,10.,12.,16.]
CUTS=[30.,30.,20.,5.]
REGIONS=['full','inner','outer','positive','negative']
TRAIN=REGIONS[:3]
TESTS=['original','wide']
SEED_WIDTH=918274
def config(p,degree=None):
    c=dict(CONFIG)
    if degree is not None:c.update(sigma_E=tuple(degree))
    return c

class Spectrum:
    def __init__(self,j):
        self.j=j
        self.p=p=load_panel(*PANELS[j])
        self.bias,self.gate,self.X,self.nu=select(p)
        self.W=folds(self.nu).astype(bool)
        self.fields={}
        inner=np.abs(self.bias)<=CUTS[j]+1.e-7
        region=[np.ones(len(self.bias),bool),inner,~inner,self.bias>=0,self.bias<0]
        self.mask=dict(zip(REGIONS,region))
        self.S=make_search(p,self.bias,self.gate,config(p,WIDTH))
        for tag,z in self.mask.items():
            f=SimpleNamespace(nu=self.nu,bias=self.bias[z],S=make_search(p,self.bias[z],self.gate,config(p,WIDTH)))
            f.evaluation=self.W[[0,2,1]]
            self.fields[tag]=f
        self.cols=np.arange(len(self.nu))
        assert not np.any(self.W[1]&self.W[2])
    def maps(self,Z,field):
        return prep_maps(Z[:,self.mask[field]],self.fields[field].S.Q)
    def single(self,field,width):
        h=copy.copy(self.fields[field]);h.S=copy.copy(h.S)
        h.S.variants=[z for z in h.S.variants if z[0]==width]
        assert len(h.S.variants)==3
        return h

def pure_checks(sp,f,Z,newlib,oldlib,choice,devices):
    Y=sp.maps(Z,f)
    W=sp.W
    ref=sp.single(f,0.)
    ref.S.variants=sp.S.variants[:12]
    gold=fit_maps_multi(oldlib,ref.S,Z[:,sp.mask[f]],W,devices=devices,dtype=np.float64,topk=1,items=choice)
    older=gold['tk_tot'][:,:,:,0].transpose(2,0,1)
    cfg=gold['tk_cfg'][:,:,:,0].transpose(2,0,1,3)
    r,_=fit(ref,newlib,Y,W,devices,choice)
    t=float(abs(older-r['loss']).max())
    c=int((cfg==r['code']).all(3).sum())
    assert t<2.e-8,t
    controls=[]
    for j in (1,2):
        X=Z.copy();rng=np.random.default_rng(SEED_WIDTH)
        mask=sp.mask[f][:,None]&W[j]
        X[:,~mask]=rng.normal(size=X[:,~mask].shape)
        assert np.array_equal(Z[:,mask],X[:,mask])
        tr=sp.maps(X,f)
        ans,_=fit(ref,newlib,tr,W,devices,choice)
        assert np.array_equal(ans['code'][:,:,j],r['code'][:,:,j])
        err=float(abs(ans['loss'][:,:,j]-r['loss'][:,:,j]).max())
        assert err<1.e-10
        controls.append(err)
    gaps=[]
    for p,k in enumerate(choice):
        for j in range(len(W)):
            v=columns(ref,newlib,k,r['code'][0,p,j])
            diff=float(abs(loss(v,Y[0])[W[j]].mean()-r['loss'][0,p,j]))
            assert diff<1.e-8
            gaps.append(diff)
    return dict(train_difference=t,counts=older.size,identical=c,adversarial=controls,energy=max(gaps))

def verify(devices,out):
    old=Library();lib=Library(wcrop=175.)
    assert lib.w[0]<=-150. and lib.w[-1]>=150.
    status={}
    for j in range(4):
        fields=['inner','outer'] if j==0 else ['full']
        sp=Spectrum(j)
        X=np.random.default_rng(SEED_WIDTH+j).normal(size=(1,*sp.X.shape))
        for field in fields:
            z=pure_checks(sp,field,X,lib,old,[1,39,58,79],devices)
            status[str(j)+'_'+field]=z
            print(j,field,z,flush=True)
    save(out/'verification.json',status)

def compute(sp,lib,field,source,devices,output):
    T=sp.maps(source,field)
    W=sp.W
    check=hashlib.sha256(T.tobytes()+W.tobytes()+sp.fields[field].bias.tobytes()).hexdigest()
    output.mkdir(exist_ok=True,parents=True)
    L=[];C=[]
    for m,width in enumerate(WIDTH):
        path=output/('w%02d.npz'%width)
        if path.is_file():
            with np.load(path,allow_pickle=False) as rec:
                assert str(rec['signature'])==check and float(rec['width'])==width
                L.append(rec['loss']);C.append(rec['config'])
        else:
            t=sp.single(field,width)
            ans,meta=fit(t,lib,T,W,devices,chunk=4)
            ans['code'][:,:,:,0]+=3*m
            L.append(ans['loss']);C.append(ans['code'])
            temp=path.with_suffix('.partial')
            with temp.open('wb') as fp:np.savez(fp,signature=check,width=width,loss=L[-1],config=C[-1])
            temp.replace(path)
            print(sp.j,field,output.name,width,round(meta['elapsed'],2),'seconds',flush=True)
    L=np.stack(L,axis=1);C=np.stack(C,axis=1)
    assert L.shape==(len(T),9,86,3) and np.isfinite(L).all()
    return dict(loss=L,code=C,signature=check)

def select_material(F,indices):
    L=F['loss'][:,indices]
    assert L.ndim==4
    n=len(L)
    p=L.reshape(n,-1,3).argmin(1)
    src,mat=np.unravel_index(p,L.shape[1:3])
    return np.asarray(indices)[src],mat

def evaluate(sp,lib,field,source,F,mode,regions):
    which=list(range(4)) if mode=='original' else list(range(9)) if mode=='wide' else [mode]
    wi,k=select_material(F,which)
    goals={rr:sp.maps(source,rr) for rr in regions}
    raw=sp.maps(source,field)
    out=[]
    for b in range(len(raw)):
        recs=[]
        for j,tr in enumerate(sp.W):
            i,wd=int(k[b,j]),int(wi[b,j])
            v=F['code'][b,wd,i,j]
            train=F['loss'][b,wd,i,j]
            estimate=columns(sp.fields[field],lib,i,v)
            err=loss(estimate,raw[b])
            assert abs(float(err[tr].mean())-train)<1e-8
            test=sp.W[[0,2,1][j]]
            values={}
            for tag,y in goals.items():
                pred=estimate if tag==field else columns(sp.fields[tag],lib,i,v)
                values[tag]=float(loss(pred,y[b])[test].mean())
            recs.append(dict(width=WIDTH[wd],name=lib.names[i],id=i,material=lib.labels()[i].tolist(),
                        config=decode(sp.fields[field].S,v),train=float(train),held=values))
        out.append(recs)
    return out

def cli():
    p=argparse.ArgumentParser()
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    p.add_argument('--maps',type=Path)
    p.add_argument('--fields',default='0,1,2,3')
    a=p.parse_args()
    a.devices=list(map(int,a.devices.split(',')))
    a.fields=list(map(int,a.fields.split(',')))
    a.out.mkdir(exist_ok=True,parents=True)
    return a

if __name__=='__main__':
    a=cli()
    verify(a.devices,a.out)
