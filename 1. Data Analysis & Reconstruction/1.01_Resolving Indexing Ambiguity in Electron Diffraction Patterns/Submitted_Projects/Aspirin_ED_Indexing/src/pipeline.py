"""TIFF folder -> consistently indexed reflection list.
python src/pipeline.py <tiff_dir> <out_dir> [--nproc 5]"""
import sys,os,glob,json,pickle,argparse,time,numpy as np,tifffile
from multiprocessing import Pool
from cell import *; from indexer import *; import peaks, ambiguity, calibrate
CFG=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'config.json')))
IDX=None; CAL=dict(scale=SCALE,P=None)
def load_cal(fn):
    j=json.load(open(fn)); CAL.update(scale=j['scale'],P=np.array(j['P']))
def get(cell=CELL):
    global IDX
    if IDX is None or IDX.cell!=cell: IDX=Indexer(cell=cell,scale=CAL['scale'],step=CFG['step'],sdD=(CFG['sdD'],CFG['sdD']))
    return IDX
def integrate(I,R,cen,D,d,c):
    H,q,ex,g,_=I.predict(R,0.0); p=uncorrect(q[:,:2]@I.lin(D).T+cen,c,CAL['P'])+c; x=np.abs(ex)/(PREC*g)
    inside=(p>9).all(1)&(p<502).all(1)&(x<CFG['xmax']); dd=np.hypot(*(p[:,None]-p[None]).transpose(2,0,1)); np.fill_diagonal(dd,99); clean=dd.min(1)>CFG['overlap']
    k=np.flatnonzero(inside&clean); out=[]; yy,xx=np.mgrid[-5:6,-5:6]; pk=d['pk']
    for i in k:
        px,py=p[i]; dd=np.hypot(pk[:,0]-px,pk[:,1]-py) if len(pk) else np.array([9.])
        if dd.min()<2: px,py=pk[dd.argmin(),:2]
        x0,y0=int(round(px)),int(round(py)); w=np.hypot(xx+x0-px,yy+y0-py)<CFG['rap']; r=d['res'][y0-5:y0+6,x0-5:x0+6]; s=d['sd'][y0-5:y0+6,x0-5:x0+6]
        I0=r[w].sum(); out.append((I0,np.sqrt((s[w]**2).sum()*2+4*max(I0,0))))
    L=g[k]*np.sqrt(np.maximum(1-x[k]**2,.1)); out=np.array(out).reshape(-1,2)       # precession Lorentz factor
    return dict(H=H[k],g=g[k],x=x[k],I=out[:,0]*L,sig=out[:,1]*L,raw=out[:,0],px=p[k])
def one(a):
    fn,cell=a; I=get(cell); d=peaks.find(tifffile.imread(fn)); pk=d['pk']; b=dict(file=os.path.basename(fn),npk=len(pk),ok=False)
    if not 8<=len(pk)<=200: return b
    cx,cy,_=friedel_centre(pk,d['cx'],d['cy']); c=np.array([cx,cy]); q=pk.copy(); g=q[:,:2]-c; k=np.hypot(*g.T)<190; q=q[k]; q[:,:2]=correct(g[k],c,CAL['P'])
    r=I.index(q,0.,0.,ntop=CFG['ntop'],recentre=False)
    if r is None: return b
    b.update({k:r[k] for k in ('L','L2','rms','nm','n')}); S=[]
    for R0 in (r['R'],I.swapped(r['R'])):                # both settings, each refined on its own
        R,ce,D,rms,nm=I.refine(R0,r['xy'],r['w'],r['c'],n=14,tols=(3,)*6+(2.5,)*8,D=r['D'],sdD=I.sdD); L,m=I.llr(R,ce,r['xy'],r['w'],sig=CFG['sig_metric'],D=D)
        S.append((R,ce,D,L-.5*np.sum((D/CFG['sdD'])**2),rms))
    b.update(R=S[0][0],cen=S[0][1],c=c,D=S[0][2],R1=S[1][0],dL=S[0][3]-S[1][3])     # dL>0: metric prefers setting 0
    b.update(integrate(I,S[0][0],S[0][1],S[0][2],d,c)); b['ok']=True; return b
def index_all(files,cell=CELL,nproc=5):
    with Pool(nproc) as p: return p.map(one,[(f,cell) for f in files],chunksize=4)
def usable(r,decoy=None):
    ok=r['ok'] and r['L']>CFG['Lmin'] and r['L']/r['n']>CFG['Lnmin'] and r['nm']>=CFG['nmin'] and len(r['H'])>=15
    if decoy is not None: ok=ok and r['L']>CFG['Lprod'] and r['L']-decoy.get('L',-99)>CFG['margin']
    return ok
