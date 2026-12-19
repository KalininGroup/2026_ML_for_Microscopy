"""Pilot metric-only serial ED indexing. Run from project root."""
import argparse,csv,json,sys,time,traceback
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
T=np.array([[0,0,1],[0,-1,0],[1,0,0]])

def sound(kind):
    try:
        import winsound
        for f,d in {'ok':[(1000,300),(1500,300)],'warning':[(700,450)],'error':[(350,300)]*3}[kind]:winsound.Beep(f,d)
    except (ImportError,OSError,RuntimeError):pass

def read(p):
    with open(p,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def triad(a,b):
    u=a/np.linalg.norm(a,axis=-1,keepdims=True);v=b-(b*u).sum(axis=-1,keepdims=True)*u
    v=v/np.linalg.norm(v,axis=-1,keepdims=True)
    return np.stack((u,v,np.cross(u,v)),axis=-1)

def rms(e):return float(np.sqrt(np.mean(e**2))) if len(e) else None

class Indexer:
    def __init__(self,B,lat,cal,a):
        self.B=B;self.Bi=np.linalg.inv(B);self.lat=lat;self.norm=np.linalg.norm(lat,axis=1);self.cal=cal;self.a=a
        self.lam=12.2639/np.sqrt(a.kv*1000*(1+a.kv*1000/1021997.9));self.rock=np.sin(np.deg2rad(a.precession))
    def zg(self,q):
        r=np.linalg.norm(q,axis=-1);return -.5*self.lam*r*r,self.rock*r+self.a.z_margin
    def seeds(self,q,response):
        v=q[np.argsort(response)[::-1][:16]];vec=[]
        for i in range(len(v)):
            vec.append((v[i],.8/(1+i*.12)))
            for j in range(i):vec.append((v[i]-v[j],1/(1+(i+j)*.1)))
        x=np.array([t[0] for t in vec]);w=np.array([t[1] for t in vec]);r=np.linalg.norm(x,axis=1)
        good=(r>.075)&(r<.75);x=x[good];w=w[good];r=r[good];keep=[]
        for i in np.argsort(w/(.2+r))[::-1]:
            if all(min(np.linalg.norm(x[i]-x[j]),np.linalg.norm(x[i]+x[j]))>self.cal*1.8 for j in keep):keep.append(i)
            if len(keep)>=18:break
        x=x[keep];w=w[keep];r=r[keep];pairs=[]
        for i in range(len(x)):
            for j in range(i):
                sin=abs(x[i,0]*x[j,1]-x[i,1]*x[j,0])/(r[i]*r[j])
                if sin>.38:pairs.append((w[i]*w[j]*sin/((.25+r[i])*(.25+r[j])),i,j))
        out=[]
        for _,i,j in sorted(pairs,reverse=True)[:self.a.pairs]:
            a,b=x[i],x[j];ra,rb=r[i],r[j];va=self.lat[abs(self.norm-ra)<.013];vb=self.lat[abs(self.norm-rb)<.013]
            if not len(va) or not len(vb):continue
            cos=(va@vb.T)/(np.linalg.norm(va,axis=1)[:,None]*np.linalg.norm(vb,axis=1)[None,:]);c=np.dot(a,b)/(ra*rb)
            ii,jj=np.where(abs(cos-c)<min(.16,.012+.013*(1/ra+1/rb)));aa,bb=va[ii],vb[jj]
            g=np.linalg.norm(np.cross(aa,bb),axis=1)>.25*np.linalg.norm(aa,axis=1)*np.linalg.norm(bb,axis=1);aa,bb=aa[g],bb[g]
            if len(aa):out.append(triad(np.r_[a,0.],np.r_[b,0.])@triad(aa,bb).transpose(0,2,1))
        return np.concatenate(out) if out else np.empty((0,3,3))
    def score(self,Rs,q):
        z0,zlim=self.zg(q);xyz=np.c_[q,z0];out=[]
        for i in range(0,len(Rs),128):
            R=Rs[i:i+128];h=np.rint((xyz[None,:,:]@R)@self.Bi.T);pred=(h@self.B.T)@R.transpose(0,2,1)
            e=np.linalg.norm(pred[:,:,:2]-q,axis=-1)/self.cal;valid=(abs(pred[:,:,2]-z0)<zlim+.025)&np.any(h!=0,axis=-1)
            out.extend(np.sum(np.exp(-.5*(e/2.5)**2)*valid,axis=1))
        return np.asarray(out)
    def assign(self,R,o,q,loose=False):
        z0,zlim=self.zg(q-o);h=np.rint((np.c_[q-o,z0]@R)@self.Bi.T).astype(int);p=h@self.B.T@R.T
        e=np.linalg.norm(p[:,:2]+o-q,axis=1)/self.cal;v=(e<(3.5 if loose else self.a.tol_px))&(abs(p[:,2]-z0)<zlim+(.025 if loose else 0))&np.any(h!=0,axis=1)
        seen=set()
        for i in np.argsort(e):
            if v[i]:
                key=tuple(h[i]);v[i]=key not in seen;seen.add(key)
        return h,p,e,v
    def fit(self,R,o,q,h,loose=False):
        g=h@self.B.T;z0,zlim=self.zg(q-o);m=self.a.center_px
        def fun(x):
            rot=Rotation.from_rotvec(x[:3]).as_matrix()@R;p=g@rot.T
            return np.r_[((p[:,:2]+x[3:]*self.cal-q)/self.cal).ravel(),np.maximum(abs(p[:,2]-z0)-zlim-(.012 if loose else 0),0)/self.cal,x[3:]*.15]
        opt=least_squares(fun,np.r_[np.zeros(3),np.clip(o/self.cal,-m,m)],bounds=([-0.12]*3+[-m]*2,[.12]*3+[m]*2),loss='soft_l1',max_nfev=35)
        return Rotation.from_rotvec(opt.x[:3]).as_matrix()@R,opt.x[3:]*self.cal
    def refine(self,R,q):
        o=np.zeros(2)
        for loose in (True,True,False):
            h,p,e,v=self.assign(R,o,q,loose)
            if v.sum()<4:break
            R,o=self.fit(R,o,q[v],h[v],loose)
        return (R,o,*self.assign(R,o,q))
    def index(self,q,response):
        seeds=self.seeds(q,response)
        if not len(seeds):return None,None,0
        scores=self.score(seeds,q);chosen=[];sym=np.diag([-1,1,-1])
        for i in np.argsort(scores)[::-1]:
            R=seeds[i]
            if all(max(np.trace(R@S.T),np.trace(R@sym@S.T))<2.998 for S in chosen):chosen.append(R)
            if len(chosen)>=self.a.refine:break
        def rank(x):return (int(x[5].sum()),-rms(x[4][x[5]]) if x[5].any() else -999.)
        best=max((self.refine(R,q) for R in chosen),key=rank);R,o,h,p,e,v=best
        if v.sum()<4:return best,None,len(seeds)
        u,_,vt=np.linalg.svd(self.B@T@self.Bi);R2=R@(u@vt).T;h2=h@T.T;R2,o2=self.fit(R2,o,q[v],h2[v]);p2=h2@self.B.T@R2.T
        e2=np.linalg.norm(p2[:,:2]+o2-q,axis=1)/self.cal;z0,zlim=self.zg(q-o2);v2=v&(e2<self.a.tol_px)&(abs(p2[:,2]-z0)<zlim)
        return best,(R2,o2,h2,p2,e2,v2),len(seeds)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',default='results');p.add_argument('--limit',type=int,default=12,help='First N frames; 0 = all');p.add_argument('--start',type=int,default=0);p.add_argument('--kv',type=float,default=200,help='Assumed accelerating voltage');p.add_argument('--precession',type=float,default=1);p.add_argument('--z-margin',type=float,default=.012);p.add_argument('--tol-px',type=float,default=1.75);p.add_argument('--center-px',type=float,default=4);p.add_argument('--pairs',type=int,default=20);p.add_argument('--refine',type=int,default=12);a=p.parse_args()
    base=Path(a.results);out=base/'step03';out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((base/'step02/reciprocal_summary.json').read_text());B=np.array(meta['reciprocal_basis_columns_A^-1']);cal=meta['calibration_A^-1_per_px'];lat=np.array([[float(r[k]) for k in ('gx_A^-1','gy_A^-1','gz_A^-1')] for r in read(base/'step02/reciprocal_lattice.csv')]);lat=lat[np.linalg.norm(lat,axis=1)<.8]
    spots=defaultdict(list)
    for s in read(base/'spots.csv'):spots[s['frame']].append(s)
    frames=read(base/'frames.csv')[a.start:];frames=frames[:a.limit] if a.limit else frames;idx=Indexer(B,lat,cal,a);statuses=[];preview=[];t=time.time()
    with open(out/'indexed_spots.csv','w',newline='') as ff,open(out/'frame_indexing.csv','w',newline='') as fs:
        sw=csv.writer(ff);fw=csv.writer(fs);sw.writerow(['frame','spot_id','h_A','k_A','l_A','h_B','k_B','l_B','x_px','y_px','intensity_aperture_counts','error_A_px','error_B_px','B_passes_gate','frame_status']);fw.writerow(['frame','candidate_spots','matched_A','matched_B_same_spots','fraction_A','rms_A_px','rms_B_same_spots_px','delta_B_minus_A_px','seed_count','status','center_dx_A_px','center_dy_A_image_px','orientation_A_crystal_to_lab','orientation_B_crystal_to_lab','center_dx_B_px','center_dy_B_image_px'])
        for j,f in enumerate(frames):
            name=f['frame'];s=spots[name];n=len(s);best=alt=None;ns=0
            if n>=8 and not int(f['center_at_edge']):
                q=np.array([[float(x['qx_A^-1']),float(x['qy_A^-1'])] for x in s]);response=np.array([float(x['dog_response']) for x in s]);best,alt,ns=idx.index(q,response)
            if best is None:
                status='insufficient_spots' if n<8 else 'no_solution';fw.writerow([name,n,0,0,0,'','','',ns,status,'','','','','','']);msg=''
            else:
                R,o,h,pred,e,v=best;m=int(v.sum());ra=rms(e[v]);rb=rms(alt[4][v]) if alt is not None else None
                span=np.linalg.svd(q[v]-q[v].mean(axis=0),compute_uv=False) if m>=3 else [0,0];status='candidate_indexed' if m>=8 and m/n>=.4 and span[1]>.12 and alt is not None else 'low_confidence'
                if alt is not None:
                    R2,o2,h2,p2,e2,v2=alt
                    for k in np.flatnonzero(v):sw.writerow([name,s[k]['spot_id'],*h[k],*h2[k],s[k]['x_px'],s[k]['y_px'],s[k]['intensity_aperture_counts'],e[k],e2[k],int(v2[k]),status])
                fw.writerow([name,n,m,int(alt[5].sum()) if alt else 0,m/n,ra,rb,rb-ra if rb is not None and ra is not None else '',ns,status,o[0]/cal,-o[1]/cal,json.dumps(R.tolist()),json.dumps(alt[0].tolist()) if alt else '',alt[1][0]/cal if alt else '',-alt[1][1]/cal if alt else '']);msg=f' | {m}/{n} | RMS {ra:.3f} px' if ra is not None else ''
                if len(preview)<6:preview.append((q,pred[:,:2]+o,v,name,status))
            statuses.append(status);print(f'[{j+1}/{len(frames)}] {Path(name).name}: {status}{msg}',flush=True);ff.flush();fs.flush()
    if preview:
        fig,axs=plt.subplots(2,3,figsize=(12,8),layout='constrained')
        for ax in axs.flat:ax.set_visible(False)
        for ax,(q,pr,v,name,status) in zip(axs.flat,preview):
            ax.set_visible(True);ax.scatter(q[:,0],q[:,1],s=14,c='gray',label='Detected');ax.scatter(q[v,0],q[v,1],s=35,facecolors='none',edgecolors='tab:blue',label='Matched');ax.scatter(pr[v,0],pr[v,1],s=14,marker='+',c='tab:red',label='Predicted A');ax.set_aspect('equal');ax.set_title(f'{Path(name).name.split("_")[0]}\n{status}: {v.sum()}/{len(v)}',fontsize=9);ax.set_xlabel('qx (1/Å)');ax.set_ylabel('qy (1/Å)')
        axs.flat[0].legend(fontsize=7);fig.suptitle('Pilot metric indexing - detected and predicted spot positions');fig.savefig(out/'indexing_preview.png',dpi=150);plt.close(fig)
    result={'frames_processed':len(statuses),**{k:statuses.count(k) for k in ['candidate_indexed','low_confidence','no_solution','insufficient_spots']},'runtime_s':round(time.time()-t,1),'voltage_kV_assumed':a.kv,'precession_deg':a.precession,'calibration_A^-1_per_px':cal,'settings':vars(a),'warning':'Pilot candidates only. A/B labels arbitrary per frame; no absolute ambiguity resolution, intensity validation, distortion correction, or completeness validation. Near-plane seeding can miss off-zone orientations; voltage assumed.'};(out/'indexing_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));return 'ok' if statuses and statuses.count('candidate_indexed')==len(statuses) else 'warning'

if __name__=='__main__':
    try:sound(main())
    except Exception:traceback.print_exc();sound('error');sys.exit(1)
