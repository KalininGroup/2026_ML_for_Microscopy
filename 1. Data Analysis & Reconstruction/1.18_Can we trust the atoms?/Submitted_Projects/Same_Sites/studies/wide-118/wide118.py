"""The ensemble of ../ensemble-118 retrained on the same procedural scenes resampled to a wider range of column spacings. Only the training data change:
network, loss, optimiser, step count, member count, detector cutoff and vote are those of ensemble-118, imported unchanged.
Usage: python -E -B wide118.py train   (GPU, METHOD118; writes weights-wide.pt and train-wide.log)"""
import sys,os,re,time,hashlib,json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT/'ensemble-118'))
import ens118 as E
FMIN,FMAX=0.7,3.2;SEEDS=tuple(range(118101,118106));STEPS=4000;DATA_SEED=118100
def hf(x):return float((x-ndi.gaussian_filter(x,1.)).std())
def rescale(x,y,f,rng):
    """image and target resampled by f (bilinear), cut or reflect-padded back to the original size. Bilinear resampling smooths pixel noise,
    so white noise is added to bring the image's high-frequency level back to what it was before resampling."""
    n=x.shape[0];s0=hf(x);a=ndi.zoom(x,f,order=1);b=ndi.zoom(y,f,order=1);m=a.shape[0]
    if m>=n:
        i,j=rng.integers(0,m-n+1,2);a=a[i:i+n,j:j+n];b=b[i:i+n,j:j+n]
    else:
        p=n-m;q=p//2;a=np.pad(a,((q,p-q),(q,p-q)),mode='reflect' if p-q<m else 'symmetric');b=np.pad(b,((q,p-q),(q,p-q)),mode='reflect' if p-q<m else 'symmetric')
    s1=hf(a);a=a+rng.normal(0,np.sqrt(max(s0*s0-s1*s1,0.)),a.shape);return a.astype(np.float32),b.astype(np.float32)
def data():
    d=Path(os.environ.get('METHOD118',ROOT/'method-118'/'data'));X=np.load(d/'images32.npy');Y=(np.load(d/'targets32.npy')*np.sqrt(2*np.pi)).astype(np.float32)
    rng=np.random.default_rng(DATA_SEED);F=np.exp(rng.uniform(np.log(FMIN),np.log(FMAX),len(X)));A=np.empty_like(X);B=np.empty_like(Y)
    for k in range(len(X)):
        a,b=rescale(X[k].astype(float),Y[k].astype(float),F[k],rng);A[k]=E.scale(a);B[k]=b
    return A,B,F
def train():
    import torch
    lines=[]
    def log(s):
        lines.append(s);print(s,flush=True)
    t=time.time();X,Y,F=data();log('wide: %d scenes, factors %.2f to %.2f (log-uniform, median %.2f), prepared in %.0f s'%(len(X),F.min(),F.max(),np.median(F),time.time()-t))
    t=time.time();S=[];last=[];nxt=max(SEEDS)+1
    for s in SEEDS:
        S.append(E.train('synthetic',(X,Y),s,STEPS,log));last.append(float(re.search(r'loss ([0-9.]+)$',lines[-1]).group(1)))
    # the failed-member rule of ensemble-118/repair.py, fixed in advance: final loss above ten times the median of the five -> next unused seed
    med=float(np.median(last))
    for k,v in enumerate(last):
        while v>10*med:
            S[k]=E.train('synthetic',(X,Y),nxt,STEPS,log);v=float(re.search(r'loss ([0-9.]+)$',lines[-1]).group(1));log('seed %d replaces seed %d: final loss %.5f'%(nxt,SEEDS[k],v));nxt+=1
    torch.save(S,HERE/'weights-wide.pt');log('trained %d members in %.0f s on %s, torch %s'%(len(S),time.time()-t,torch.cuda.get_device_name(0),torch.__version__))
    log('sha256 '+hashlib.sha256((HERE/'weights-wide.pt').read_bytes()).hexdigest());(HERE/'train-wide.log').write_text('\n'.join(lines)+'\n')
def detect(img,ms):
    maps=np.stack([E.norm(D) for D in E.apply(ms,img)]);return E.arms(img,maps,*E.DET),E.arms(img,maps,E.DET[0],0.)['ensemble']
def dev():
    """Zhang blocks 1 and 2, the development blocks: does training on resampled scenes hurt on the repeated scans? Writes dev.json."""
    old=E.load(ROOT/'ensemble-118'/'weights-synthetic.pt');new=E.load(HERE/'weights-wide.pt');get=E.R.frames();T={'starter':[],'old':[],'wide':[]}
    for b in(1,2):
        C=E.R.consensus(get,b,None)
        for k in C['test']:
            img=C['imgs'][k];A,_=detect(img,old);Bn,_=detect(img,new);t=E.site_table(dict(starter=A['starter'],old=A['ensemble'],wide=Bn['ensemble']),C['shifts'][k],C)
            for a in T:T[a].append(t[a])
    out={}
    for a,L in T.items():
        t={k:sum(x[k] for x in L) for k in L[0]};out[a]=dict(columns=t['columns'],found=t['found'],spurious=t['spurious'],pairs=t['pairs'],pairs_measured=t['pairs_measured'],pairs_percent=100*t['pairs_measured']/t['pairs'],spacing_error_px=t['spacing_error_sum']/max(t['pairs_measured'],1))
    (HERE/'dev.json').write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
ARMS=('starter','old','old_no_vote','wide','wide_no_vote')
def cohort(which):
    inp=ROOT/'identity'/'inputs'/which
    with np.load(inp/'images.npz',allow_pickle=False) as v:im={k:v[k] for k in v.files}
    return [im['values'][im['cut'][i]:im['cut'][i+1]].reshape(im['shape'][i]).astype(float) for i in range(len(im['shape']))]
def run():
    """the 94 Wei images and the ten experimental frames, once: detections of every arm, stored for tally.py"""
    lock=json.loads((HERE/'protocol.lock.json').read_text())
    for f,h in lock['files'].items():assert hashlib.sha256((HERE/f).read_bytes()).hexdigest()==h,f+' changed after the lock'
    assert not (HERE/'detections.npz').exists(),'the run was already made'
    old=E.load(ROOT/'ensemble-118'/'weights-synthetic.pt');new=E.load(HERE/'weights-wide.pt');out={}
    for which in('wei','experimental'):
        D={a:[] for a in ARMS}
        for x in cohort(which):
            A,an=detect(x,old);Bn,bn=detect(x,new)
            for a,p in(('starter',A['starter']),('old',A['ensemble']),('old_no_vote',an),('wide',Bn['ensemble']),('wide_no_vote',bn)):D[a].append(np.asarray(p,float).reshape(-1,2))
        for a in ARMS:
            out['%s_%s'%(which,a)]=np.concatenate(D[a]) if D[a] else np.empty((0,2));out['%s_%s_cut'%(which,a)]=np.cumsum([0]+[len(p) for p in D[a]])
        print(which,len(D['starter']),{a:int(sum(len(p) for p in D[a])) for a in ARMS},flush=True)
    np.savez_compressed(HERE/'detections.npz',**out)
if __name__=='__main__':{'train':train,'dev':dev,'run':run}[sys.argv[1]]()
