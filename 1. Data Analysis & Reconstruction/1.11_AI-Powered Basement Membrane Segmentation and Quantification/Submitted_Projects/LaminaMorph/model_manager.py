"""LaminaMorph: build validated release assets locally and fetch them on demand."""
from pathlib import Path
import tempfile, hashlib, shutil, json, zipfile, urllib.request, os, sys
from functools import lru_cache

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'model_manifest.json'
BASE='https://github.com/Juaco2r/LaminaMorph/releases/download/v1.0.0/'
TEM_SHA='51a7d667444e1379cd92415b029537782f6c10e8bf20cf18de17472f98f682e0'
NAMES={'TEM':'E6_TEM','SEM':'E4_SEM'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()

def unpack(src,d,mod):
    names=['tem.pt','config.json']+(['S3_decoder.pt'] if mod=='SEM' else [])
    with zipfile.ZipFile(src) as z:
        for name in names:
            hits=[i for i in z.infolist() if Path(i.filename).name==name]
            if len(hits)!=1 or hits[0].file_size>250_000_000:
                raise ValueError(f'{src.name}: missing, duplicate or oversized {name}. Contents: {z.namelist()[:15]}')
            with z.open(hits[0]) as f,(d/name).open('xb') as out: shutil.copyfileobj(f,out)
    c=json.loads((d/'config.json').read_text(encoding='utf-8-sig'))
    expected='TEM E6 fold_all final' if mod=='TEM' else 'TEM E4 Fold 0 final'
    if c.get('source')!=expected or c.get('widths')!=[32,64,128,256,512,512,512,512]:
        raise ValueError(f'Unexpected {mod} config: {c}')
    return {n:sha(d/n) for n in names}

def verify(d,files):
    return all((d/k).is_file() and sha(d/k)==v for k,v in files.items())

def install(d,target,files):
    if target.exists():
        if not verify(target,files): raise FileExistsError(f'Existing weights differ: {target}')
    else:
        try: d.rename(target)
        except OSError:
            if not verify(target,files): raise

@lru_cache(maxsize=2)
def ensure(mod):
    info=json.loads(MANIFEST.read_text())[mod]
    folder=NAMES[mod]
    target=ROOT/'models'/folder
    if verify(target,info['files']): return target
    if target.exists(): raise ValueError('Local weights differ from release manifest')
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tmp=Path(tmp)
        src=tmp/'download.zip'
        with urllib.request.urlopen(BASE+folder+'.zip',timeout=90) as r,src.open('wb') as out:
            while chunk:=r.read(1048576):
                out.write(chunk)
                if out.tell()>250_000_000: raise ValueError('Download too large')
        if sha(src)!=info['sha256']: raise ValueError('Release SHA256 mismatch')
        d=tmp/'bundle'
        d.mkdir()
        if unpack(src,d,mod)!=info['files']: raise ValueError('Weights mismatch')
        install(d,target,info['files'])
    return target

def patch(s):
    if 'from model_manager import ensure' in s: return s
    lines=s.splitlines(keepends=True)
    matches=[i for i,line in enumerate(lines) if 'st.write(' in line and 'Model bundle' in line]
    if len(matches)!=1: raise ValueError('Unexpected app.py. Check Model bundle line.')
    i=matches[0]
    indent=lines[i][:len(lines[i])-len(lines[i].lstrip())]
    lines[i]=''.join(indent+line+'\n' for line in """from model_manager import ensure, NAMES
st.write('Model bundle', NAMES[mod] + ' (on demand)')
if mode == 'Predict':
    try:
        with st.spinner('Checking model weights…'):
            directory = ensure(mod)
    except Exception as exc:
        st.error(f'{mod} weights unavailable ({type(exc).__name__}). Try Synthetic demo or Use a mask.')
        st.stop()""".splitlines())
    s=''.join(lines)
    compile(s,'app.py','exec')
    return s

def prepare(downloads):
    import torch, numpy as np
    from membrane.inference import load_model,segment
    torch.set_num_threads(2)
    app=ROOT/'app.py'
    updated=patch(app.read_text(encoding='utf-8-sig'))
    models=ROOT/'models'
    models.mkdir(exist_ok=True)
    assets=downloads/'LaminaMorph_release_v1'
    assets.mkdir(exist_ok=True)
    manifest={}
    for mod,filename in [('TEM','E6_TEM.zip'),('SEM','E4_web.zip')]:
        src=downloads/filename
        if mod=='TEM' and sha(src)!=TEM_SHA: raise ValueError('Unexpected E6 ZIP checksum')
        with tempfile.TemporaryDirectory(dir=models) as tmp:
            d=Path(tmp)/'bundle'
            d.mkdir()
            files=unpack(src,d,mod)
            if mod=='SEM':
                base=models/'E4_TEM'/'tem.pt'
                if sha(base)!=files['tem.pt']:
                    old,new=[torch.load(f,map_location='cpu',weights_only=True) for f in (base,d/'tem.pt')]
                    if old.keys()!=new.keys() or any(not torch.equal(old[k],new[k]) for k in old):
                        raise ValueError('SEM base differs from local E4_TEM. Check Colab export before proceeding.')
                    del old,new
            model=load_model(d,'S1' if mod=='TEM' else 'S3')
            y=segment(model,np.random.default_rng(42).integers(0,256,(512,512),dtype=np.uint8))
            if y.shape!=(512,512) or not np.isin(y,[0,1]).all(): raise ValueError('Inference failed')
            del model
            dest=assets/(NAMES[mod]+'.zip')
            with zipfile.ZipFile(dest,'w') as z:
                for name in files: z.writestr(zipfile.ZipInfo(name),(d/name).read_bytes())
            manifest[mod]=dict(sha256=sha(dest),files=files)
            install(d,models/NAMES[mod],files)
            print(mod,'CPU smoke test OK',dest,manifest[mod]['sha256'])
    MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    app.write_text(updated,encoding='utf-8')
    print('Ready. Upload only the two generated ZIPs:',assets)

if __name__=='__main__':
    prepare(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads')
