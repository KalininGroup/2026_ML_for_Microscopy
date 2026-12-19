"""Planted-truth battery. Full path: TIFF -> peaks -> index -> integrate -> resolve. Baseline = per-frame metric-only choice."""
import sys,os,json,glob,pickle,numpy as np,time
from cell import *; import simulate,pipeline,ambiguity,tifffile
SC=sys.argv[1]; HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def setting(R,Rt,tol=4.):
    """0/1 = which setting the indexed orientation is in, relative to truth; -1 = wrong lattice orientation"""
    B=Bmat(CELL); Bi=np.linalg.inv(B); best=(99,-1)
    for k,M in enumerate(OPS):
        for Z in (np.eye(3),np.diag([-1,-1,1.])):
            a=np.degrees(np.arccos(np.clip((np.trace(R.T@Z@Rt@(B@M@Bi))-1)/2,-1,1)));  best=min(best,(a,k//2))
    return best[1] if best[0]<tol else -1
def evaluate(tag,recal=False,**kw):
    d=f'{SC}/plant_{tag}'; simulate.make(d,BL,CE,P=CALP,**kw); files=sorted(glob.glob(d+'/*.tiff')); cal=HERE+'/results/calibration.json'
    if recal:
        import calibrate as c; PK=[p for p in c.load(files) if 15<=len(p[2])<=200]; P=c.calibrate(PK); cal=f'{SC}/cal_{tag}.json'; json.dump(dict(scale=SCALE,P=P.tolist()),open(cal,'w'))
    pipeline.load_cal(cal); pipeline.IDX=None; F=pipeline.index_all(files); pipeline.IDX=None; FD=pipeline.index_all(files,(10.2,7.9,10.9,90.,102.,90.)); pipeline.IDX=None; T=np.load(d+'_truth.npz')['R']
    t=np.array([setting(f['R'],T[i]) if f['ok'] else -2 for i,f in enumerate(F)]); u=np.array([pipeline.usable(f,fd) for f,fd in zip(F,FD)]); import heldout as HO; fr=[f for f,k in zip(F,u) if k]; tu=t[u]
    ambiguity.normalise(fr); s,z,info=ambiguity.solve(fr); good=tu>=0; est=np.where(s>0,0,1); acc=np.mean(est[good]==tu[good]); flip=acc<.5; acc=max(acc,1-acc)
    dL=np.array([f['dL'] for f in fr]); m=np.where(dL>0,0,1); macc=np.mean(m[good]==tu[good]); pooled=np.sum(s*dL)                    # >0: keep global sign
    gl=bool((pooled<0)==flip); hc=good&(z>3)
    r=dict(tag=tag,n_frames=len(F),n_usable=int(u.sum()),n_wrong_lattice=int((~good).sum()),n_right_lattice=int(good.sum()),acc_intensity=float(acc),acc_metric_only=float(macc),
       global_setting_correct=gl,pooled_dL=float(abs(pooled)),median_z=float(np.median(z)),n_conf=int(hc.sum()),acc_conf=float(np.mean(((est if not flip else 1-est)[hc])==tu[hc])) if hc.any() else None,
       obs_per_frame=float(np.median([len(f['H']) for f in fr])),peaks_per_frame=float(np.median([f['npk'] for f in fr])),nm=float(np.median([f['nm'] for f in fr])),rms=float(np.median([f['rms'] for f in fr])),heldout_delta_cc=HO.heldout([f for f in fr]),**{k:float(v) for k,v in info.items()},kw={k:v for k,v in kw.items()})
    print(json.dumps(r),flush=True); pickle.dump((F,t,u,s,z),open(d+'.pkl','wb')); os.system(f'rm -rf {d}'); pickle.dump(FD,open(d+'_decoy.pkl','wb')); return r
PKL=pickle.load(open(HERE+'/results/peaks_real.pkl','rb'))   # real peak lists; frames with <=9 peaks are the blank backgrounds; A=np.load(HERE+'/data/stack.npy',mmap_mode='r'); k=[i for i,p in enumerate(PKL) if len(p[2])<=9]; BL=[np.array(A[i]) for i in k]; CE=[np.array(PKL[i][:2]) for i in k]
CALP=np.array(json.load(open(HERE+'/results/calibration.json'))['P'])
if __name__=='__main__':
    print('blank frames',len(BL)); out=[]
    for a in json.loads(sys.argv[2]): out.append(evaluate(**a)); json.dump(out,open(HERE+'/results/'+sys.argv[3],'w'),indent=1)
