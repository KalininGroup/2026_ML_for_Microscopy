"""Recorded frames only. Project log power on two angular harmonics for an optical diagnostic."""
from signals import DATA,VOLS,WORK,np,cv2,os
from concurrent.futures import ProcessPoolExecutor
import csv
win=np.outer(np.hanning(388),np.hanning(388)).astype('float32')
freq=np.fft.fftfreq(400)*400
u,v=np.meshgrid(freq,freq)
r2=u*u+v*v
band=(r2>=6**2)&(r2<=45**2)
angular=np.stack([(u*u-v*v)[band],(2*u*v)[band]],axis=1)
angular=angular/np.sqrt((angular**2).sum(axis=0))
def describe(path):
    img=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE).astype(np.float32)
    assert img.shape==win.shape
    d=cv2.dft(np.pad((img-img.mean())*win,((0,12),(0,12))),flags=cv2.DFT_COMPLEX_OUTPUT)
    xy=d[band]
    logp=np.log(np.maximum(1e-12,(xy**2).sum(axis=1)))
    return logp @ angular
def build(v):
    out=WORK/'spectrum'
    out.mkdir(exist_ok=True,parents=True)
    with (DATA/v/'dataset_labels.csv').open(encoding='utf-8-sig')as f:
        rows=list(csv.DictReader(f))
    points=np.array([[int(r[c]) for c in ('iz','ix','iy')] for r in rows])
    vals=np.stack([describe(DATA/v/r['filename']) for r in rows])
    np.savez(out/(v+'.npz'),points=points,vals=vals)
    return v
def pairs(v):
    with np.load(WORK/'spectrum'/(v+'.npz')) as f:
        values={tuple(p):a for p,a in zip(f['points'],f['vals'])}
    obs=[];target=[]
    for (z,x,y),a in values.items():
        if z>0 and (x or y):
            obs.append((values[-z,x,y]-a)/(2*z))
            target.append([x,y])
    return np.array(obs),np.array(target)
def normalized(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def evaluate():
    from lock import verify
    verify()
    with (DATA/'volumes.csv').open(encoding='utf-8-sig')as f:
        dates={r['volume_id']:r['acquired_date'] for r in csv.DictReader(f)}
    a={v:pairs(v) for v in VOLS}
    align={}
    for v,(x,y) in a.items():
        align[v]=normalized(x).T@normalized(y)/len(y)
    rows=[]
    for v,(x,y) in a.items():
        # Orthogonal Procrustes alignment, combining other dates only. Includes reflection.
        matrix=np.mean([align[k] for k in a if dates[k]!=dates[v]],axis=0)
        left,_,right=np.linalg.svd(matrix)
        pred=normalized(x)@left@right
        dot=(pred*normalized(y)).sum(axis=1)
        rows.append(dict(volume=v,date=dates[v],n=len(y),opposite=float((dot<=0).mean()),
                         cosine=float(dot.mean()),x_miss=float(np.mean((pred[:,0]*y[:,0])[y[:,0]!=0]<=0)),
                         y_miss=float(np.mean((pred[:,1]*y[:,1])[y[:,1]!=0]<=0))))
    with (WORK/'optics.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(sum(r['n'] for r in rows),'pairs; mean volume error',np.mean([r['opposite'] for r in rows]))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='build':
        with ProcessPoolExecutor(int(os.environ.get('WORKERS','5')))as pool:
            for v in pool.map(build,VOLS):print(v,flush=True)
    elif sys.argv[1]=='evaluate':evaluate()

