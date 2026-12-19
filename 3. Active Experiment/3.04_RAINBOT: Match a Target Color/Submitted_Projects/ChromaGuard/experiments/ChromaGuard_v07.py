"""ChromaGuard v0.7: saturation headroom experiments from the evaluated v0.3 ZIP.
Run from ChromaGuard-Qatar. No existing files are overwritten. Uses official scorer.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys, time, zipfile
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

EXPECTED_MODEL='4085fe3296cadd554d02ac83e64985e526f1b6dbaeb55ed62ae9a34638932f43'
EXPECTED_ZIP='70aefce1a2fc5d12fd69fd8c89eadd79ecd6161018c1679ed3fe6b2ee47a757b'
CONFIGS={'baseline':'baseline','headroom_linear':'linear','headroom_smooth':'smooth'}
EXTENSION=r'''

# v0.7: prevent new clipping caused by gain correction. No inference of
# unavailable original RGB values and no recipe-specific processing.
_v03_correct = correct
_V07_MODE = __CONFIG__

def _v07_lut(observed, target, mode):
    x=np.arange(256,dtype=np.float64)[:,None]
    observed=np.asarray(observed,dtype=np.float64)
    target=np.asarray(target,dtype=np.float64)
    gain=target/np.maximum(observed,1.)
    y=x*gain
    for c in range(3):
        o,t,g=observed[c],target[c],gain[c]
        if not (25<=o<250 and 20<=t<250 and 1<g<=2):
            continue
        # Leave the baseline correction unchanged through the reference.
        # Above it, retain monotonic headroom instead of hard clipping.
        sel=x[:,0]>o; d=x[sel,0]-o; L=255-o; R=255-t
        if mode=='linear':
            y[sel,c]=t+R*d/L
        elif mode=='smooth':
            k=(g*L/R-1)/L
            y[sel,c]=t+g*d/(1+k*d)
        else:
            raise ValueError('Unknown v0.7 mode')
    return np.clip(y,0,255).astype(np.uint8).reshape(1,256,3)

def _v07_colour(image,info,baseline):
    h,w=image.shape[:2]; wells=info['wells']; spots=[]
    for row,below in zip('ABC','BCD'):
        for col in range(1,6):
            keys=[r+str(c) for r in (row,below) for c in (col,col+1)]
            if not all(k in wells for k in keys): continue
            x,y=np.mean([wells[k] for k in keys],axis=0).astype(int)
            patch=image[max(0,y-3):min(h,y+4),max(0,x-3):min(w,x+4)]
            if patch.size: spots.append(patch.reshape(-1,3))
    if not spots: return baseline
    observed=np.median(np.concatenate(spots),axis=0)
    target=np.asarray(info['plastic'],dtype=np.float64)
    if target.shape!=(3,) or np.any(target<20) or np.any(observed<25) or np.any(observed>=250):
        return baseline
    return cv2.LUT(image,_v07_lut(observed,target,_V07_MODE))

def correct(image,info):
    baseline,flags=_v03_correct(image,info)
    return _v07_colour(image,info,baseline),flags
'''

def sha(b): return hashlib.sha256(b).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--submission',type=Path,default=Path('ChromaGuard_learned_submission.zip'))
    p.add_argument('--upstream',type=Path,default=Path('upstream'))
    p.add_argument('--candidates',nargs='+',choices=list(CONFIGS),default=list(CONFIGS))
    p.add_argument('--mode',choices=['plain','hard','both'],default='hard')
    p.add_argument('--seeds',nargs='+',type=int,default=[941,1051])
    p.add_argument('--package',choices=[k for k in CONFIGS if k!='baseline'])
    a=p.parse_args()
    archive=a.submission.resolve(); root=a.upstream.resolve(); folder=Path('v07_headroom_experiments').resolve(); folder.mkdir(exist_ok=True)
    if sha(archive.read_bytes())!=EXPECTED_ZIP: p.error('Input ZIP differs from the evaluated v0.3 submission; use the original.')
    with zipfile.ZipFile(archive) as z:
        src=z.read('filter.py'); model=z.read('detector_v03.npz')
    if sha(model)!=EXPECTED_MODEL: p.error('Unexpected model hash')
    entries={}
    for name,cfg in CONFIGS.items():
        d=folder/name; d.mkdir(exist_ok=True)
        code=src if name=='baseline' else src+EXTENSION.replace('__CONFIG__',repr(cfg)).encode('utf-8')
        compile(code,str(d/'filter.py'),'exec')
        (d/'filter.py').write_bytes(code); (d/'detector_v03.npz').write_bytes(model)
        entries[name]=(d/'filter.py',sha(code))
    out=folder/'results.json'; rows=json.loads(out.read_text()) if out.exists() else []
    if not (root/'scoring.py').is_file() or not (root/'data/index.json').is_file(): p.error('Official scoring.py or data/index.json not found')
    scorer_hash=sha((root/'scoring.py').read_bytes()); index_hash=sha((root/'data/index.json').read_bytes())
    def matches(r,name,mode,seed):
        return all(r.get(k)==v for k,v in dict(candidate=name,mode=mode,seed=seed,filter_sha256=entries[name][1],model_sha256=EXPECTED_MODEL,scorer_sha256=scorer_hash,index_sha256=index_hash,status='ok').items())
    if a.package:
        # Require discovery and additional validation seeds, plus original photos.
        name=a.package
        keys={(r['mode'],r['seed']) for r in rows if matches(r,name,r.get('mode'),r.get('seed')) and any(matches(b,'baseline',r['mode'],r['seed']) for b in rows)}
        if not {('plain',0),('hard',941),('hard',1051),('hard',1153),('hard',1259)}.issubset(keys): p.error('Package blocked: need paired plain and hard seeds 941, 1051, 1153 and 1259.')
        pairs=[]
        for mode,seed in sorted(keys):
            c=next(r for r in rows if matches(r,name,mode,seed)); b=next(r for r in rows if matches(r,'baseline',mode,seed)); pairs.append((mode,seed,c,b))
        for mode,seed,c,b in pairs:
            print(mode,seed,'candidate',round(c['score'],4),'baseline',round(b['score'],4),'kept',round(c['kept'],4),'F1',round(c['flags_f1'],4))
        hard=[(c,b) for m,s,c,b in pairs if m=='hard']; plain=next((c,b) for m,s,c,b in pairs if m=='plain')
        if any(c['kept']<.85 or c['slowest_photo_s']>=9 or abs(c['flags_f1']-b['flags_f1'])>1e-8 for m,s,c,b in pairs): p.error('Safety gate failed: colour preservation, runtime headroom or flag equivalence')
        if any(c['score']>=b['score'] for c,b in hard) or plain[0]['score']>plain[1]['score']+.05: p.error('No consistent hard improvement / unacceptable plain regression. Keep v0.3.')
        dest=folder/f'ChromaGuard_v07_{name}_submission.zip'
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            z.write(entries[name][0],'filter.py'); z.write(entries[name][0].parent/'detector_v03.npz','detector_v03.npz')
        with zipfile.ZipFile(dest) as z: assert z.testzip() is None
        print('Candidate packaged:',dest,'SHA256:',sha(dest.read_bytes())); return
    sys.path.insert(0,str(root))
    from scoring import score,load_filter
    jobs=([('plain',0)] if a.mode in ('plain','both') else [])+([('hard',s) for s in a.seeds] if a.mode in ('hard','both') else [])
    for mode,seed in jobs:
        for name in a.candidates:
            if any(matches(r,name,mode,seed) for r in rows): print('SKIP',name,mode,seed,flush=True); continue
            path,digest=entries[name]; started=time.perf_counter(); print('\n',mode,seed,name,flush=True)
            rec=dict(candidate=name,mode=mode,seed=seed,filter_sha256=digest,model_sha256=EXPECTED_MODEL,scorer_sha256=scorer_hash,index_sha256=index_hash)
            def progress(n,total):
                if n%50==0 or n==total: print(f' {n}/{total}',flush=True)
            try:
                rec.update(score(load_filter(str(path)),str(root/'data'),light=mode=='hard',anomalies=mode=='hard',seed=seed,progress=progress)); rec['status']='ok'
                print(f"score={rec['score']:.3f} match={rec['match']:.3f} stable={rec['stable']:.3f} kept={rec['kept']:.3f} F1={rec['flags_f1']:.3f}",flush=True)
            except Exception as exc:
                rec.update(status='failed',error=f'{type(exc).__name__}: {exc}'); print(rec['error'],flush=True)
            rec['elapsed_s']=round(time.perf_counter()-started,2); rows.append(rec)
            tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(rows,indent=2),encoding='utf-8'); tmp.replace(out)
    print('\nPaired results:')
    for mode,seed in jobs:
        for r in sorted((r for r in rows if r.get('candidate') in a.candidates and matches(r,r['candidate'],mode,seed)),key=lambda r:r['score']): print(mode,seed,r['candidate'],round(r['score'],4),round(r['flags_f1'],4))
    print('Results saved:',out)

if __name__=='__main__': main()
