"""Global detector geometry from the cell metric: scale, ellipticity, third-order lens distortion.
Input: peak lists. No intensities, atoms or space group."""
import sys,json,os,pickle,time,numpy as np,glob,tifffile
from multiprocessing import Pool
from scipy.optimize import least_squares
from indexer import *; import peaks
def pk1(fn): d=peaks.find(tifffile.imread(fn)); return d['cx'],d['cy'],d['pk']
def load(files,n=5):
    with Pool(n) as p: return p.map(pk1,files,chunksize=8)
def run(PK,scale,P,sdD,Lgood=50,nproc=5,cell=CELL,step=1.2,lnmin=1.2):
    I=Indexer(cell=cell,scale=scale,sdD=(sdD,sdD),step=step); global _f
    def _f(i):
        cx,cy,pk=PK[i]; pk=pk.copy(); cx,cy,_=friedel_centre(pk,cx,cy); c=np.array([cx,cy]); g=pk[:,:2]-c; k=np.hypot(*g.T)<190; g=g[k]; pk=pk[k]; pk[:,:2]=correct(g,c,P)
        r=I.index(pk,0.,0.,ntop=40,recentre=False)
        if r is None: return None
        o=dict(L=r['L'],rms=r['rms'],n=r['n'],nm=r['nm'],D=r['D'],c=c,M=None)
        if r['L']>Lgood and r['L']/r['n']>lnmin:
            H,q,ex,_,_=I.predict(r['R']); p=q[:,:2]@I.lin(r['D']).T+r['cen']; d=np.hypot(*(pk[:,None,:2]-p[None]).transpose(2,0,1)); j=d.argmin(1); ok=d[np.arange(len(j)),j]<2.2
            o['M']=(g[ok],q[j[ok],:2]/scale)
        return o
    with Pool(nproc) as p: return p.map(_f,range(len(PK)),chunksize=4)
def fit(G,ridge=1.):
    """robust regression of (measured - ideal) on the polynomial; centre and in-plane rotation free per frame"""
    fid=np.concatenate([np.full(len(m['M'][0]),i) for i,m in enumerate(G)]); g=np.concatenate([m['M'][0] for m in G]); q=np.concatenate([m['M'][1] for m in G])
    X=np.concatenate([design(m['c'],m['M'][0]) for m in G]); n=np.bincount(fid); nm=X.shape[1]; e=(g-q).T.ravel(); Z=np.zeros_like(X); A=np.block([[X,Z],[Z,X]]); f2=np.r_[fid,fid+len(n)]; J=np.r_[-q[:,1],q[:,0]]
    W=np.ones(len(g))
    for _ in range(12):
        w=np.r_[W,W]; den=np.bincount(f2,w); cen=lambda v:v-(np.bincount(f2,w*v)/den)[f2]
        Ac=np.stack([cen(a) for a in A.T],1); ec=cen(e); Jc=cen(J); ff=np.r_[fid,fid]; jj=np.bincount(ff,w*Jc*Jc); rot=lambda v:v-(np.bincount(ff,w*Jc*v)/jj)[ff]*Jc
        Ac=np.stack([rot(a) for a in Ac.T],1); ec=rot(ec); P=np.linalg.solve((Ac*w[:,None]).T@Ac+ridge*np.eye(2*nm),(Ac*w[:,None]).T@ec)
        r=(ec-Ac@P).reshape(2,-1); rr=np.hypot(*r); s=1.48*np.median(rr)/1.4; W=1/(1+(rr/(2*s))**2)**2
    return P.reshape(2,nm).T,s
def calibrate(PK,scale=SCALE,log=print,sds=(.012,.008,.005,.003,.002,.002)):
    P=None
    for it,sd in enumerate(sds):
        t=time.time(); r=run(PK,scale,P,sd); g=[x for x in r if x and x['M']]; D=np.array([x['D'] for x in g]); L=np.array([x['L'] if x else -99 for x in r])
        P,s=fit(g); log(f"it{it} prior sd {sd} n={len(PK)} good={len(g)} L>30:{(L>30).sum()} L>60:{(L>60).sum()} rms {np.median([x['rms'] for x in g]):.2f} px robust sd(D) {np.round(1.48*np.median(abs(D-np.median(D,0)),0),4)} polynomial resid {s:.2f} px {time.time()-t:.0f}s",flush=True)
    return P
if __name__=='__main__':
    files=sorted(glob.glob(sys.argv[1]+'/*.tiff')); PK=[p for p in load(files) if 15<=len(p[2])<=200]
    P=calibrate(PK); json.dump(dict(scale=SCALE,P=P.tolist(),monomials=MON),open(sys.argv[2],'w'))
