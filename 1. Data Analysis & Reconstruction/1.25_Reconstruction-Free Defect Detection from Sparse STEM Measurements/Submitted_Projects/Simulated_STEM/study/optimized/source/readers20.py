"""Twenty-percent physical readers. No training, frame control or model downloads."""
import os,sys,json,ctypes as ct,platform,hashlib
from pathlib import Path
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d
import lattice,scan,reference
from build_kernel import sha
if not __debug__:raise RuntimeError('Run with Python assertions enabled.')
SIZE=(1024,1024)
M=209715
RULEBOOK=json.loads((D/'calibration.json').read_bytes())
RULES=('continuous','tuned','archived','top1','top10','top40','top150')
def prescribed(key):
    if type(key)!=int or not 0<=key<2**32:raise ValueError('field ID outside the supported range')
    rng=np.random.default_rng([24081507,key,0,8])
    y,x=np.ogrid[:1024,:1024]
    phases=rng.integers(0,40,size=8,dtype=np.int32)
    lookup=np.zeros(40,bool)
    lookup[list(range(0,40,5))]=True
    mask=lookup[(x+2*y+phases[y//128])%40]
    gap=int(mask.sum())-M
    if gap:mask.flat[rng.choice(np.flatnonzero(mask if gap>0 else ~mask),abs(gap),replace=False)]=gap<0
    assert int(mask.sum())==M
    return mask
def observable(image,m):
    if (type(image)!=np.ndarray or image.dtype!=np.dtype('float32') or image.shape!=SIZE
            or not image.flags.c_contiguous or type(m)!=np.ndarray or m.shape!=SIZE or m.dtype!=bool
            or not m.flags.c_contiguous or m.sum()!=M):
        raise ValueError('Invalid shape, dtype, memory layout or address count')
    v=image[m]
    if not np.isfinite(v).all() or not np.isnan(image[~m]).all():raise ValueError('Wrong measured support')
    image.setflags(write=False);m.setflags(write=False)
    values=v.astype(np.float64)
    bound=max(1.e-10,float(np.max(np.abs(values)))*np.finfo(np.float32).eps)
    return bool(np.std(values)>32*bound)
def baseline(z,m,g,dense):
    if dense:
        a=reference.reconstruct(z,m,g)
        if not np.isfinite(a).all() or a[m].tobytes()!=z[m].tobytes():raise ArithmeticError('Completion changed measured values')
        use=np.ones_like(m)
    else:a,use=z,m
    return lattice.score(a,use,scan.with_values(g,use,a)),a

class Native:
    """Use only locally compiled libraries in a caller-controlled trusted directory."""
    def __init__(self,folder):
        p=Path(folder)
        if p.is_symlink():raise ValueError('Use a local build directory')
        lib=p/'reader.bin';meta=p/'kernel.json'
        if lib.is_symlink() or meta.is_symlink():raise ValueError('Linked library or build receipt')
        record=json.loads(meta.read_bytes())
        if (record['source_sha256']!=sha(D/'sparse.cpp') or record['binary_sha256']!=sha(lib) or
                record['machine']!=platform.machine() or record['platform']!=sys.platform):
            raise ValueError('Rebuild natively on this computer in a new directory')
        self.lib=ct.CDLL(str(lib.resolve()))
        def array(t,shape):return np.ctypeslib.ndpointer(dtype=t,shape=shape,flags=('ALIGNED','C_CONTIGUOUS'))
        def method(name,*args):
            f=getattr(self.lib,name);f.argtypes=list(args);f.restype=ct.c_int
            def run(*vals):
                if f(*vals)!=0:raise ArithmeticError('Unsupported native geometry or rounding mode')
            return run
        X=array('int64',(M,));V=array('float64',(M,))
        Z=array('float32',SIZE);Mask=array('bool',SIZE)
        F=array('float64',(2,2));Off=array('float64',(2,));R=array('float64',(1024,))
        Tab=array('int32',(65536,));Agg=array('float64',(3,2,80,80));C=array('float64',(2,80,80))
        XS=array('uint16',(M,));IS=array('int32',(M,))
        XD=array('uint16',SIZE);ID=array('int32',SIZE)
        Pair=np.ctypeslib.ndpointer(dtype='float64',ndim=2,flags=('ALIGNED','C_CONTIGUOUS'))
        self.sparse=method('sparse_geometry',X,X,V,F,Off,R,Tab,XS,IS,Agg)
        self.dense=method('dense_geometry',Z,Mask,F,Off,R,Tab,R,R,XD,ID,C)
        self.fill=method('complete',Z,Mask,XD,array('float64',(80,80)),R,R,Z,Agg)
        self.sw=method('sparse_weighted',X,X,V,XS,IS,ct.c_int,Pair,C,C,ct.c_double,Pair)
        self.dw=method('dense_weighted',Z,XD,ID,R,R,ct.c_int,Pair,C,C,ct.c_double,Pair)
    def score(self,z,m,g,dense):
        n=len(g['xy'])
        sites=np.ascontiguousarray(g['xy'],dtype='float64')
        if sites.shape!=(n,2) or not np.isfinite(sites).all():raise ArithmeticError('Invalid sites')
        F,off,drift=(np.ascontiguousarray(g[k],dtype='float64') for k in ('reciprocal','offset','drift'))
        ij=g['ij']+128
        if ij.shape!=(n,2) or ij.min()<0 or ij.max()>=256:raise ArithmeticError('Unsupported lattice address')
        table=np.full(65536,-1,np.int32)
        table[ij[:,0]*256+ij[:,1]]=np.arange(n)
        size=SIZE if dense else (M,)
        code=np.empty(size,np.uint16);ids=np.empty(size,np.int32)
        moments=np.zeros((3,2,80,80))
        if dense:
            y=g['_y'];v=z[y,g['_x']].astype(float)
            def avg(a):return gaussian_filter1d(np.bincount(y,a,minlength=1024).astype(float),12,mode='nearest')
            dim=avg(None);mu=avg(v)/dim;sd=np.sqrt(np.maximum(1e-20,avg(v*v)/dim-mu*mu))
            cell=np.zeros((2,80,80))
            self.dense(z,m,F,off,drift,table,mu,sd,code,ids,cell)
            mean=gaussian_filter(cell[1],1.15,mode='wrap')/np.maximum(gaussian_filter(cell[0],1.15,mode='wrap'),1.e-10)
            image=np.empty_like(z)
            self.fill(z,m,code,mean,mu,sd,image,moments)
            if not np.isfinite(image).all() or image[m].tobytes()!=z[m].tobytes():raise ArithmeticError('Completion changed measured values')
        else:
            x,y,v=(np.ascontiguousarray(g[k],dtype=t) for k,t in (('_x','int64'),('_y','int64'),('_obs','float64')))
            self.sparse(x,y,v,F,off,drift,table,code,ids,moments)
            image=z
        mass,val,val2=gaussian_filter(moments,(0.,0.,1.15,1.15),mode='wrap')
        mass=np.maximum(mass,1.e-10)
        profile=val/mass
        var=np.maximum(val2/mass-profile**2,.002)
        bg=float(np.quantile(profile,.05))
        stats=np.zeros((n,2))
        if dense:self.dw(image,code,ids,mu,sd,n,sites,profile,var,bg,stats)
        else:self.sw(x,y,v,code,ids,n,sites,profile,var,bg,stats)
        return lattice.standard(stats[:,0]/np.sqrt(np.maximum(stats[:,1],1.e-10))),image

def decisions(score,arm):
    book=RULEBOOK[arm];t=book['tuned']
    c=max([0]+[k for k,(v,f) in enumerate(zip(score,book['continuous']['minimum']),1) if v>f])
    h=int((score>t['H']).sum())
    r=h if h<t['trigger'] else max(h,int((score>=t['cut']).sum()))
    return dict(continuous=c,tuned=r,archived=int((score>4.25).sum()),
                top1=1,top10=10,top40=40,top150=150)
def order(scores):
    if len(scores)<150 or not np.isfinite(scores).all():raise ArithmeticError('Invalid physical score list')
    return np.argsort(-scores,kind='stable')
def near(scores,indices,arm):
    s=scores[indices]
    if np.any((-np.diff(s))<=2.2e-9+2.2e-10*np.maximum(abs(s[1:]),abs(s[:-1]))):return True
    h=RULEBOOK[arm];p=h['tuned'];v=s[:150]
    return any(np.any(np.abs(v-cut)<=1.1e-9+1.1e-10*abs(v)) for cut in
                (4.25,p['H'],p['cut'],np.asarray(h['continuous']['minimum'])))
def fit(z,m,arm,native=None):
    """Call observable(z,m) first. Input support must be the projected 20% mask."""
    if arm not in ('direct','completed'):raise ValueError('Unknown readout')
    dense=arm=='completed'
    g=lattice.register(z,m)
    if not g['ok'] or not len(g['xy']):return dict(status='withheld',reason=g['reason'] or 'No supported sites')
    fallback=False
    if native is not None:
        try:
            scores,image=native.score(z,m,g,dense)
            indices=order(scores)
            fallback=near(scores,indices,arm)
        except ArithmeticError:
            fallback=True
    if native is None or fallback:
        scores,image=baseline(z,m,g,dense)
        indices=order(scores)
    top=indices[:150]
    ranked=np.column_stack((g['xy'][top],scores[top]))
    selected=decisions(ranked[:,2],arm)
    result=dict(status='issued',ranked=ranked.tolist(),calls=selected,
                reported=ranked[:selected['continuous'],:2].copy().tolist(),fallback=fallback)
    return dict(**result,xy=g['xy'],scores=scores,order=indices,image=image)
def read(z,m,arm,native=None):
    if not observable(z,m):return dict(status='withheld',reason='Insufficient contrast at float32 precision')
    try:return fit(z,m,arm,native)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError,IndexError) as err:
        return dict(status='withheld',reason=str(err))
