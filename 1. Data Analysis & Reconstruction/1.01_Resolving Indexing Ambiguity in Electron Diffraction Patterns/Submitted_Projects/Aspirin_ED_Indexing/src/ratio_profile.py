"""Global a/c decision from the metric, pooled over consistently indexed frames:
profile the score versus e, where a=a0(1+e/2), c=c0(1-e/2) (b, beta, volume ~fixed). Frames enter in the consensus setting."""
import sys,json,pickle,numpy as np,tifffile,os; sys.path.insert(0,__file__.rsplit('/',1)[0])
import pipeline,peaks; from indexer import *; from multiprocessing import Pool
R=sys.argv[1]; raw=sys.argv[2]; F=pickle.load(open(R+'/index_true.pkl','rb')); D=pickle.load(open(R+'/index_decoy.pkl','rb')); pipeline.load_cal(R+'/calibration.json')
import pandas as pd; fr=pd.read_csv(R+'/frames.csv').set_index('file')
U=[f for f,d in zip(F,D) if pipeline.usable(f,d) and f['file'] in fr.index]
E_=np.linspace(-.012,.012,25)
def prof(f):
    d=peaks.find(tifffile.imread(raw+'/'+f['file'])); pk=d['pk']; c=f['c']; g=pk[:,:2]-c; k=np.hypot(*g.T)<190; q=pk[k].copy(); q[:,:2]=correct(g[k],c,pipeline.CAL['P'])
    w=np.clip(np.log(q[:,2]/2.5),.2,3); w/=w.mean(); xy=q[:,:2]; R0=f['R'] if fr.loc[f['file'],'setting']>0 else f['R1']; out=[]
    for e in E_:
        a,b,cc,al,be,ga=CELL; I=Indexer(cell=(a*(1+e/2),b,cc*(1-e/2),al,be,ga),scale=pipeline.CAL['scale'],step=30,dmin_t=3,sdD=(.004,.004))
        Rr,ce,Dd,rms,nm=I.refine(R0,xy,w,f['cen'],n=10,tols=(2.5,)*10,D=f['D'],sdD=I.sdD); L,_=I.llr(Rr,ce,xy,w,sig=.6,D=Dd); out.append(L-.5*np.sum((Dd/.004)**2))
    return np.array(out)
if __name__=='__main__':
    with Pool(5) as p: Pm=np.array(p.map(prof,U,chunksize=2))
    tot=Pm.sum(0); np.savez(R+'/ratio_profile.npz',e=E_,P=Pm)
    rng=np.random.default_rng(0); bs=[E_[np.argmax(Pm[rng.integers(len(Pm),size=len(Pm))].sum(0))] for _ in range(1000)]
    # half-frame consistency: two random halves
    h=rng.random(len(Pm))<.5
    o=dict(n_frames=len(U),e_best=float(E_[tot.argmax()]),e_bootstrap_mean=float(np.mean(bs)),e_bootstrap_sd=float(np.std(bs)),frac_bootstrap_e_gt0=float(np.mean(np.array(bs)>0)),
       e_half1=float(E_[Pm[h].sum(0).argmax()]),e_half2=float(E_[Pm[~h].sum(0).argmax()]),delta_score_e_plus_vs_minus_0p3=float(np.interp(.003,E_,tot)-np.interp(-.003,E_,tot)),
       expected_if_given_cell_and_setting_right=0.003)
    json.dump(o,open(R+'/ratio_profile.json','w'),indent=1); print(o)
