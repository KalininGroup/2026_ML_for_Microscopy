"""Laptop-only multi-anchor nonlinear residual calibration (research only).
Run from ChromaGuard-Qatar. No changes to the submitted v0.3 ZIP.
Train on synthetic lighting pairs, hold out entire photo sets and augmentation
seeds. Target = original v0.3 image, NOT independently measured true colour.
A passing reconstruction gate permits a full local benchmark, not submission.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, json, sys, time, zipfile
from pathlib import Path
import numpy as np

ZIP_SHA='70aefce1a2fc5d12fd69fd8c89eadd79ecd6161018c1679ed3fe6b2ee47a757b'
MODEL_SHA='4085fe3296cadd554d02ac83e64985e526f1b6dbaeb55ed62ae9a34638932f43'
TRAIN=(2017,2029,2039)
VALID=(2053,2063)
TEST=(2081,2083)
RIDGE=0.0003
STRENGTHS={'half':.5,'full':1.}
CAP=8/255
# The same implementation is embedded in runtime candidates.
FEATURES=r'''
def _v10_anchors(im,info):
    h,w=im.shape[:2]; wells=info['wells']; patches=[]; positions=[]
    for a,b in zip('ABC','BCD'):
        for c in range(1,6):
            keys=[r+str(k) for r in (a,b) for k in (c,c+1)]
            if not all(k in wells for k in keys): continue
            x,y=np.mean([wells[k] for k in keys],axis=0).astype(int)
            p=im[max(0,y-3):min(h,y+4),max(0,x-3):min(w,x+4)].reshape(-1,3)
            if len(p)>=9:
                patches.append(p); positions.append([x/w-.5,y/h-.5])
    if len(patches)<8: return None
    rgb=np.concatenate(patches).astype(float); obs=np.median(rgb,axis=0)
    target=np.asarray(info['plastic'],dtype=float)
    if target.shape!=(3,) or np.any(~np.isfinite(target)) or np.any((target<20)|(target>=250)) or np.any((obs<25)|(obs>=250)): return None
    m=np.array([np.median(p,axis=0) for p in patches]); xy=np.array(positions)
    norm=np.log(np.maximum(m,12)/obs)
    # Robust distributions and a regularized spatial fit. No well identities,
    # recipes, filenames, timestamps, or known liquid values enter features.
    q=np.percentile(norm,[10,90],axis=0)
    texture=np.median([np.percentile(p,90,axis=0)-np.percentile(p,10,axis=0) for p in patches],axis=0)
    X=np.column_stack([np.ones(len(xy)),xy]); weight=1/(1+(np.linalg.norm(norm,axis=1)/.12)**2)
    B=np.linalg.solve(X.T@(weight[:,None]*X)+np.diag([1e-6,.03,.03]), X.T@(weight[:,None]*norm))
    g=np.log(target/obs)
    f=np.r_[g/.2,q[0]/.1,q[1]/.1,texture/20,B[1:].reshape(-1)/.2,np.mean(rgb>=250,axis=0)*4]
    return obs,target,np.clip(f,-4,4)

def _v10_context(f):
    # Fixed nonlinear basis, with no learned image- or well-specific lookup.
    # Linear, squared and selected gain interactions with reference features.
    z=np.asarray(f,dtype=float)
    return np.r_[1.,z,.5*z*z, .5*(z[:3,None]*z[None,3:]).reshape(-1)]

def _v10_base(x,obs,target,c):
    return np.clip(np.asarray(x,dtype=float)*(target[c]/max(obs[c],1)),0,255).astype(np.uint8).astype(float)/255

def _v10_design(x,obs,target,c,context):
    x=np.asarray(x,dtype=float).reshape(-1); b=_v10_base(x,obs,target,c)
    t=target[c]/255; z=b-t; q=b*z
    # Anchored at black and at the known white reference. No inverse claim
    # for a clipped channel. Monotonic LUT enforced after prediction.
    out=np.concatenate([q[:,None]*context[None,:],(q*z)[:,None]*context[None,:]],axis=1)
    out[x>=255]=0
    return b,out

def _v10_lut(anchor,coef,strength):
    obs,target,f=anchor; ctx=_v10_context(f); x=np.arange(256); cols=[]
    for c in range(3):
        b,d=_v10_design(x,obs,target,c,ctx)
        y=b+strength*np.clip(d@coef[c],-8/255,8/255)
        y=np.maximum.accumulate(np.minimum(np.clip(y,0,1),b[-1]))
        cols.append(np.rint(y*255).astype(np.uint8))
    return np.column_stack(cols).reshape(1,256,3)
'''
exec(FEATURES)
NFEAT=2*len(_v10_context(np.zeros(21)))

RUNTIME=r'''
_v10_original_correct=correct
_V10_COEF=np.asarray(__COEFS__,dtype=float)
_V10_STRENGTH=__STRENGTH__
def correct(image,info):
    baseline,flags=_v10_original_correct(image,info)
    anchor=_v10_anchors(image,info)
    if anchor is None: return baseline,flags
    return cv2.LUT(image,_v10_lut(anchor,_V10_COEF,_V10_STRENGTH)),flags
'''

def sha(b): return hashlib.sha256(b).hexdigest()
def save(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8'); tmp.replace(path)

def sample_xy(p,info,shape,rng):
    h,w=shape[:2]; xs=[]; ys=[]
    # Training metadata only: sample liquid wells, omit known spoiled wells.
    for name in p.get('liquids',{}):
        if name in p.get('anomalies',[]): continue
        x,y=map(int,info['wells'][name]); r=int(info['radius'][name]); n=16
        ang=rng.uniform(0,2*np.pi,n); rad=np.sqrt(rng.uniform(0,1,n))*max(r-1,0)
        xs.extend(np.clip(np.rint(x+rad*np.cos(ang)).astype(int),0,w-1)); ys.extend(np.clip(np.rint(y+rad*np.sin(ang)).astype(int),0,h-1))
    return np.asarray(ys,dtype=int),np.asarray(xs,dtype=int)

def stats(): return [np.zeros((3,NFEAT,NFEAT)),np.zeros((3,NFEAT)),np.zeros(3,dtype=float)]

def add(st,anchor,x,y,weight=1.):
    if anchor is None: return
    obs,target,f=anchor; ctx=_v10_context(f)
    for c in range(3):
        b,d=_v10_design(x[:,c],obs,target,c,ctx); delta=y[:,c]-b
        st[0][c]+=weight*(d.T@d); st[1][c]+=weight*(d.T@delta); st[2][c]+=weight*len(delta)

def fit(groups):
    A=sum(s[0] for s in groups); B=sum(s[1] for s in groups); N=sum(s[2] for s in groups)
    return np.stack([np.linalg.solve(A[c]+RIDGE*max(N[c],1)*np.eye(NFEAT),B[c]) for c in range(3)])

def evaluate_records(records,coef):
    ss=np.zeros(3); n=0
    for anchor,x,y in records:
        obs,target,_=anchor
        base=np.column_stack([_v10_base(x[:,c],obs,target,c) for c in range(3)])
        ss[0]+=np.sum((base-y)**2)
        for j,strength in enumerate(STRENGTHS.values(),1):
            lut=_v10_lut(anchor,coef,strength)[0]
            out=np.column_stack([lut[x[:,c],c] for c in range(3)])/255
            ss[j]+=np.sum((out-y)**2)
        n+=y.size
    if not n: raise RuntimeError('No held-out samples')
    vals=np.sqrt(ss/n)*255
    return dict(samples=n,baseline=float(vals[0]),half=float(vals[1]),full=float(vals[2]))

def train(root,folder):
    from scoring import new_light,info_for
    from PIL import Image
    index=json.loads((root/'data/index.json').read_text(encoding='utf-8'))
    groups={}; records={}; originals={}; used=0; skipped=0
    for i,p in enumerate(index['photos']):
        group=p['set']; st=groups.setdefault(group,stats()); rec=records.setdefault(group,{s:[] for s in VALID}); orig=originals.setdefault(group,[])
        im=np.asarray(Image.open(root/'data'/p['file']).convert('RGB')); info=info_for(p,index['plastic_rgb'])
        anchor=_v10_anchors(im,info); ys,xs=sample_xy(p,info,im.shape,np.random.default_rng([2010,i]))
        if anchor is None or not len(xs): skipped+=1; continue
        x=im[ys,xs]; obs,target,_=anchor
        y=np.column_stack([_v10_base(x[:,c],obs,target,c) for c in range(3)])
        # Identity pairs constrain corrections on original photos. Weight 1.5
        # relative to each augmentation, not a claim that originals are ideal.
        add(st,anchor,x,y,1.5); orig.append((anchor,x.copy(),y))
        for s in TRAIN+VALID:
            aug=new_light(im,np.random.default_rng([s]+[ord(ch) for ch in p['id']]))
            a=_v10_anchors(aug,info); ax=aug[ys,xs]
            if a is None: continue
            if s in TRAIN: add(st,a,ax,y)
            else: rec[s].append((a,ax.copy(),y))
        used+=1
        if (i+1)%50==0 or i+1==len(index['photos']): print('Visited',i+1,'/',len(index['photos']),flush=True)
    print('Photos used:',used,'Skipped:',skipped,flush=True)
    if len(groups)!=6 or any(np.any(s[2]<=0) for s in groups.values()): raise RuntimeError('Expected six valid experimental groups')
    cv={}; plain={}
    for held in groups:
        coef=fit([v for k,v in groups.items() if k!=held]); cv[held]={}
        for s in VALID:
            cv[held][str(s)]=evaluate_records(records[held][s],coef)
            print('Held out',held,'seed',s,cv[held][str(s)],flush=True)
        plain[held]=evaluate_records(originals[held],coef)
        print('Original drift',held,plain[held],flush=True)
    summary={}; approved=[]
    for name in STRENGTHS:
        pairs=[r for group in cv.values() for r in group.values()]
        group_improvements=[1-np.mean([r[name] for r in group.values()])/np.mean([r['baseline'] for r in group.values()]) for group in cv.values()]
        base=float(np.mean([r['baseline'] for r in pairs])); candidate=float(np.mean([r[name] for r in pairs])); drift=float(np.mean([r[name] for r in plain.values()]))
        improvement=1-candidate/base
        # Predeclared conservative screen, not a statistical significance test.
        ok=bool(improvement>=.01 and sum(v>0 for v in group_improvements)>=4 and min(group_improvements)>=-.02 and drift<=1.)
        summary[name]=dict(baseline=base,candidate=candidate,relative_improvement=improvement,groups_improved=int(sum(v>0 for v in group_improvements)),worst_group_change=float(min(group_improvements)),original_drift_rgb_rmse=drift,passes=ok)
        if ok: approved.append(name)
        print('SCREEN',name,summary[name],flush=True)
    report=dict(train_seeds=TRAIN,validation_seeds=VALID,benchmark_seeds=TEST,photos_used=used,photos_skipped=skipped,group_cv=cv,original_drift=plain,summary=summary,approved=approved,coefficients=fit(list(groups.values())).tolist())
    save(folder/'training.json',report); return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--submission',type=Path,default=Path('ChromaGuard_learned_submission.zip'))
    p.add_argument('--upstream',type=Path,default=Path('upstream'))
    p.add_argument('--train-only',action='store_true')
    p.add_argument('--benchmark',action='store_true',help='Run only candidates that pass the reconstruction screen')
    a=p.parse_args(); root=a.upstream.resolve(); folder=Path('v10_multireference_experiments').resolve(); folder.mkdir(exist_ok=True)
    if not a.submission.is_file(): p.error('Missing original v0.3 ZIP')
    if sha(a.submission.read_bytes())!=ZIP_SHA: p.error('Original evaluated ZIP hash mismatch')
    with zipfile.ZipFile(a.submission) as z: src=z.read('filter.py'); model=z.read('detector_v03.npz')
    if sha(model)!=MODEL_SHA: p.error('Original model hash mismatch')
    if not (root/'scoring.py').is_file() or not (root/'data/index.json').is_file(): p.error('Missing official upstream scorer or dataset')
    sys.path.insert(0,str(root)); from scoring import score,load_filter
    key=dict(script_sha256=sha(Path(__file__).read_bytes()),scorer_sha256=sha((root/'scoring.py').read_bytes()),index_sha256=sha((root/'data/index.json').read_bytes()),submission_sha256=ZIP_SHA)
    meta=folder/'training_key.json'; tr=folder/'training.json'
    if tr.exists() and meta.exists() and json.loads(meta.read_text())==key:
        report=json.loads(tr.read_text()); print('Reusing matching training report')
    else:
        report=train(root,folder); save(meta,key)
    print('Training report:',tr,'Approved candidates:',report['approved'])
    if not a.benchmark or a.train_only: return
    if not report['approved']: print('STOP: no candidate passed. Preserve v0.3.'); return
    entries={}
    for name in ['baseline']+report['approved']:
        d=folder/name; d.mkdir(exist_ok=True)
        code=src if name=='baseline' else src+b'\n'+FEATURES.encode()+RUNTIME.replace('__COEFS__',repr(report['coefficients'])).replace('__STRENGTH__',repr(STRENGTHS[name])).encode()
        compile(code,str(d/'filter.py'),'exec'); (d/'filter.py').write_bytes(code); (d/'detector_v03.npz').write_bytes(model); entries[name]=(d/'filter.py',sha(code))
    out=folder/'results.json'; rows=json.loads(out.read_text()) if out.exists() else []
    for mode,seed in [('plain',0)]+[('hard',s) for s in TEST]:
        for name,(path,digest) in entries.items():
            k=dict(**key,candidate=name,mode=mode,seed=seed,filter_sha256=digest)
            if any(r.get('status')=='ok' and all(r.get(t)==v for t,v in k.items()) for r in rows): print('SKIP',mode,seed,name); continue
            print(mode,seed,name,flush=True); start=time.perf_counter(); row=dict(k)
            def progress(n,total):
                if n%50==0 or n==total: print(f' {n}/{total}',flush=True)
            try:
                row.update(score(load_filter(str(path)),str(root/'data'),light=mode=='hard',anomalies=mode=='hard',seed=seed,progress=progress)); row['status']='ok'
                print(f"score={row['score']:.4f} match={row['match']:.4f} stable={row['stable']:.4f} kept={row['kept']:.4f} F1={row['flags_f1']:.4f}",flush=True)
            except Exception as e: row.update(status='failed',error=f'{type(e).__name__}: {e}'); print(row['error'],flush=True)
            row['elapsed_s']=round(time.perf_counter()-start,2); rows.append(row); save(out,rows)
    print('Local development benchmark saved:',out,'No submission ZIP created.')
if __name__=='__main__': main()
