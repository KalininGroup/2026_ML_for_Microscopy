"""Private validation of the pinned study. No synthetic test or transfer mode."""
from pathlib import Path
import hashlib, json, os, sys, time, argparse, csv
from collections import Counter
from datetime import datetime
import numpy as np
HOME=Path(__file__).resolve().parent
def check(ok,message):
    if not ok: raise ValueError(message)
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def rows(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,content):p.write_text(json.dumps(content,allow_nan=False,indent=2)+'\n',encoding='utf-8')
def now():return datetime.now().astimezone().isoformat()
pin=read(HOME/'pinned.json')
for k,h in pin['hashes'].items():check(sha(HOME/k)==h,k)
origin=read(HOME/'origin.json')
check(sha(HOME/'Protocol.md')==origin['protocol'] and sha(HOME/'pinned.json')==origin['pinned'],'Protocol or starter changed')
sys.path.insert(0,str(HOME/'upstream'))
from atoms_challenge import baseline,data,metrics,run,download,restricted_pickle,sources
for mod in (baseline,data,metrics,run,download,restricted_pickle,sources):
    check(Path(mod.__file__).resolve().parent==HOME/'upstream/atoms_challenge','Unexpected module')
targets={'raw':['0.8075','0.7532'],'gaussian':['0.9797','0.4727']}

def extract(source,out,limit):
    # Same mapping as prepare.particlelocseg. Select parents by index before
    # looking up any corresponding frame, dataframe or coordinates.
    spec=sources.SOURCES['ladder']
    p=download.verify(source,spec)
    with p.open('rb') as f: archive=restricted_pickle.load(f,allow_pandas=True)
    check(len(archive['images'])==len(archive['dataframes'])==len(archive['benchmark_sets'])==500,'unexpected source shape')
    def validation():
        for i in range(limit):
            group=f'particlelocseg-ladder-{i:05d}'
            if data.split_for_group(group)!='validation':continue
            shape=np.asarray(archive['images'][i]).shape
            fr=archive['dataframes'][i]
            xy=data.to_xy(np.column_stack([fr['x'],fr['y']]),shape,'fraction-xy')
            batch=archive['benchmark_sets'][i]
            check(len(batch)==12,'unexpected variant count')
            for j,image in enumerate(batch):
                check(np.shape(image)==shape,'variant dimensions')
                level=f'noise-{j:02d}'
                yield dict(image_id=group+'-'+level,image=image,xy=xy,group_id=group,split='validation',
                           domain='procedural-synthetic',noise_level=level,pixel_size_nm='',source=spec['file'])
    data.save_dataset(validation(),out,dict(dataset='ParticleLocSeg synthetic ladder',source='https://doi.org/10.5281/zenodo.10887716',
               source_md5=spec['md5'],license='CC BY 4.0',units='pixels',split='validation',max_scenes=limit))
    return spec['md5']

def validate(folder,limit):
    manifest=data.read_manifest(folder)
    group_ids={f'particlelocseg-ladder-{i:05d}' for i in range(limit)
               if int(hashlib.sha256(f'particlelocseg-ladder-{i:05d}'.encode()).hexdigest()[:8],16)%5==0}
    expected={f'{g}-noise-{j:02d}':(g,f'noise-{j:02d}') for g in group_ids for j in range(12)}
    check(len(group_ids)==(9 if limit==30 else 96),'group count')
    check(len(manifest)==len(expected) and set(expected)=={r['image_id'] for r in manifest},'image count')
    check(len(list((folder/'images').glob('*.npz')))==len(expected),'extra files')
    for r in manifest:
        i=r['image_id']
        check(r['split']=='validation' and expected[i]==(r['group_id'],r['noise_level']),'incorrect group')
        check(r['file']=='images/'+i+'.npz','manifest path')
    return manifest

def perform(source,out,limit):
    out.mkdir(parents=True,exist_ok=False)
    tic=time.perf_counter()
    log={'started':now(),'source_revision':pin['revision'],'private':True,'split':'validation','limit':limit,
         'script_sha256':sha(__file__),'protocol_sha256':origin['protocol'],'status':'running'}
    save(out/'receipt.json',log)
    try:
        log['md5']=extract(source,out/'frames',limit)
        man=validate(out/'frames',limit)
        log['images']=len(man)
        log['prepared_s']=time.perf_counter()-tic
        print('Validation only.',limit,'parent limit.',len(man),'images.',flush=True)
        reference=run.run_baselines(out/'frames',out/'baseline',split='validation',tolerance=2.,sigma=1.,min_distance=4,threshold=.25)
        log['baseline_s']=time.perf_counter()-tic-log['prepared_s']
        per=rows(out/'baseline/per_image.csv')
        check(Counter((z['image_id'],z['method']) for z in per)==Counter((m['image_id'],k) for m in man for k in targets),'incomplete')
        observed={}
        for name in targets:
            replay=run.evaluate(out/'frames',out/'baseline/predictions.csv',out/('check-'+name),
                                split='validation',tolerance=2.,method=name)
            check(reference['methods'][name]==replay['methods'][name],'scorer discrepancy')
            check(rows(out/('check-'+name)/'per_image.csv')==[z for z in per if z['method']==name],'image scores')
            metric=reference['methods'][name]['all_images']
            observed[name]=[format(metric['f1'],'.4f'),format(metric['mean_error_px'],'.4f')]
        print('F1 and mean error (px):',observed,flush=True)
        log['rounded']=observed
        if limit==30:
            check(observed==targets,'STOP before development. Four published values differ.')
        else:
            pilot=out.parent/'pilot'
            rr=read(pilot/'receipt.json')
            check(rr['status']=='verified' and rr['rounded']==targets and rr['script_sha256']==sha(__file__),'pilot changed')
            for file,digest in rr['hashes'].items():check(sha(pilot/file)==digest,'pilot digest')
            ids={r['image_id'] for r in rows(pilot/'frames/manifest.csv')}
            for key in ['per_image.csv','predictions.csv']:
                check(rows(pilot/'baseline'/key)==[r for r in rows(out/'baseline'/key) if r['image_id'] in ids],key)
            log['exact_overlap']=len(ids)
        log['hashes']={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='receipt.json'}
        log['status']='verified'
    except Exception as e:
        log.update(status='stopped',reason=str(e));raise
    finally:
        log['seconds']=time.perf_counter()-tic
        log['finished']=now()
        save(out/'receipt.json',log)
    return log

def run_all(source,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    p=perform(source,out/'pilot',30)
    check(p['rounded']==targets and p['status']=='verified','pilot failed')
    d=perform(source,out/'development',500)
    print('Repeated predictions and per-image scores:',d['exact_overlap'],flush=True)
    return p,d
if __name__=='__main__':
    app=argparse.ArgumentParser()
    app.add_argument('source',type=Path);app.add_argument('out',type=Path)
    opt=app.parse_args()
    run_all(opt.source,opt.out)
