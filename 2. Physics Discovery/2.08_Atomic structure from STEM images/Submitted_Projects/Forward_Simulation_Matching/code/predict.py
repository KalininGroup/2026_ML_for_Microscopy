import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, pyarrow.parquet as pq, io, re, time
from collections import Counter
from PIL import Image
from xfer import *
from evalstruct import to_struct, rmsd_A
LAT=pd.read_pickle('lat_rank.pkl'); C2=pd.read_pickle('cands2.pkl'); meta=pd.read_pickle('meta2.pkl')
def pf(s):
    f=re.search(r'formula is (\S+)\.',s).group(1); out={}
    for e,c in re.findall(r'([A-Z][a-z]?)(\d*)',f): out[e]=out.get(e,0)+(int(c) if c else 1)
    return out
RAW={}
for s in ('train','test'):
    df=pq.read_table(os.path.join(os.environ.get('STEM_DATA','../data'),'%s-00000-of-00001.parquet'%s)).to_pandas()
    for _,r in df.iterrows(): RAW[r['id']]=dict(img=np.array(Image.open(io.BytesIO(r['image']['bytes'])).convert('L'),np.uint8),q=r['question'],ans=r['answer'],split=s)
class Tmpl: pass
def load_templates(ids):
    T=[]
    for i in ids:
        L,A,els,fr=parse_answer(RAW[i]['ans']); t=Tmpl(); t.id=i; t.els=els; t.fr=fr; t.L=L; t.A=A; t.g=A[2]; t.rho=L[1]/L[0]; t.n=len(els); t.comp=Counter(els); t.area=L[0]*L[1]*np.sin(np.deg2rad(A[2])); T.append(t)
    return T
def lat_candidates(sid,topk=2):
    d=LAT['train' if RAW[sid]['split']=='train' else 'test']; g=d[d.id==sid].sort_values('p',ascending=False).head(topk); return g
def angle(u,v): return np.degrees(np.arccos(np.clip(u@v/np.linalg.norm(u)/np.linalg.norm(v),-1,1)))
def zdist(m): return sum(abs(Z[s]-Z[e]) for s,e in m.items())
R1=Rend()
NFIT=60
def predict(sid,templates,K=40,topk_a=1,verbose=False):
    I=RAW[sid]['img'].astype(float); F=pf(RAW[sid]['q']); c2=C2[sid]
    if c2 is None: return None
    picks=lat_candidates(sid,topk_a)
    vecs=[np.array([x['vx'],x['vy']]) for x in c2['cands']]; vecs+= [-v for v in vecs]
    fe=set(F)
    # candidate templates by composition
    cand=[]
    for T in templates:
        if T.id==sid: continue
        maps=mappings(T.comp,F)
        if not maps: continue
        same=int(set(T.els)==fe); cand.append((-same,min(zdist(m) for m in maps),T,maps))
    cand.sort(key=lambda x:(x[0],x[1])); ncand_comp=len(cand)
    best=None; nfit=0; fits=[]
    for _,pr in picks.iterrows():
        a0=np.array([pr.vx,pr.vy]); La=np.linalg.norm(a0)
        # restrict templates by shape feasibility
        used=0
        for _,_,T,maps in cand:
            if used>=K: break
            for sa in (1,-1):
                a=sa*a0
                Bs=[v for v in vecs if abs(np.linalg.norm(v)/La-T.rho)<0.07*T.rho+0.01 and abs(angle(a,v)-T.g)<3.5]
                # dedupe b
                ub=[]
                for v in Bs:
                    if not any(np.linalg.norm(v-u)<0.05 for u in ub): ub.append(v)
                if not ub: continue
                used+=1
                for b in ub[:2]:
                    for m in maps:
                        nums=np.array([Z[m[s]] for s in T.els]); 
                        sc,t=fit_translation(R1,I,a,b,T.fr[:,:2],nums,refine=False); nfit+=1
                        pen=1e-3*zdist(m); fits.append(dict(sc=sc,T=T,m=m,a=a,b=b,t=t))
                        if best is None or sc-pen>best['sc']-best['pen']:
                            best=dict(sc=sc,pen=pen,T=T,m=m,a=a,b=b,t=t,sid=pr.id)
    if best is None: return dict(ok=False,ncand=ncand_comp,nfit=nfit)
    T,m,a,b=best['T'],best['m'],best['a'],best['b']
    cross=a[0]*b[1]-a[1]*b[0]; zf=T.fr[:,2].copy()
    if cross<0: zf=(1-zf)%1.0   # left-handed in image coords -> view from other side
    La_,Lb_=np.linalg.norm(a),np.linalg.norm(b); gam=angle(a,b)
    gam_out=T.g if abs(gam-T.g)<1.5 else gam
    els=[m[s] for s in T.els]; fr=np.column_stack([T.fr[:,0],T.fr[:,1],zf])
    fits.sort(key=lambda f:-f['sc'])
    return dict(ok=True,fits=fits[:NFIT],ncc=best['sc'],L=[La_,Lb_,T.L[2]],A=[90,90,gam_out],els=els,fr=fr,tid=T.id,ncand=ncand_comp,nfit=nfit,flip=bool(cross<0))
def score(sid,pred):
    L,A,els,fr=parse_answer(RAW[sid]['ans']); tr=to_struct(L,A,els,fr)
    if pred is None or not pred.get('ok'): return dict(a_err=np.nan,rms=np.nan,rmsn=np.nan,ok=False)
    ps=to_struct(pred['L'],pred['A'],pred['els'],pred['fr']); r=rmsd_A(ps,tr)
    return dict(a_err=abs(pred['L'][0]-L[0]),rms=(r[0] if r else np.nan),rmsn=(r[1] if r else np.nan),matched=r is not None,ok=True,ncc=pred['ncc'])
if __name__=='__main__':
    ids=meta[(meta.split=='train')&(meta.p99>40)].id.tolist(); rng=np.random.RandomState(0); val=list(rng.choice(ids,int(sys.argv[1]),replace=False))
    tmpl=load_templates(meta[meta.split=='train'].id.tolist()); print('templates',len(tmpl)); rows=[]; t0=time.time()
    for sid in val:
        p=predict(sid,tmpl); s=score(sid,p); s.update(id=sid,ncand=(p or {}).get('ncand'),nfit=(p or {}).get('nfit'),tid=(p or {}).get('tid')); rows.append(s)
        print(sid.split('-')[0],{k:(round(v,3) if isinstance(v,float) else v) for k,v in s.items() if k in('a_err','rms','rmsn','ncc','ncand','nfit')},round(time.time()-t0),'s',flush=True)
    D=pd.DataFrame(rows); D.to_pickle('val_run1.pkl')
    print('--- n=%d  no prediction: %d'%(len(D),(~D.ok).sum()))
    ok=D[D.ok]; print('a MAE %.3f | RMSD(Å): mean %.3f median %.3f | share<0.1: %.2f | normalized rms median %.3f | unmatched %d'%(ok.a_err.mean(),ok.rms.mean(),ok.rms.median(),(ok.rms<0.1).mean(),ok.rmsn.median(),(~ok.matched).sum()))
