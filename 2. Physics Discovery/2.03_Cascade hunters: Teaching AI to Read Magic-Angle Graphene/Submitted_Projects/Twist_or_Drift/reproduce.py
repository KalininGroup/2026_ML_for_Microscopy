"""Reproduce the two proposed CSVs using pinned public inputs in a fresh directory.

The scored path needs only a CPU. Measured fits also support one or more local
CUDA devices. Uncertainties use the stored synthetic calibration summaries.
"""
from pathlib import Path
import argparse, csv, hashlib, json, os, re, shutil, subprocess, sys
HERE=Path(__file__).resolve().parent
REV='1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc'
SOURCE='omniscale-ai/cascade-hunters'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok,why):
    if not ok:raise RuntimeError(why)


def inventory(scope):
    folders=['theory/ipt/']
    if scope in ('scored','both','full'):folders.append('pseudo/')
    if scope in ('real','both','full'):folders.extend(('experiment/wong2020/','experiment/oh2021/'))
    # Include the single CT-QMC spectrum needed by the block-order regression test.
    if scope=='both':folders.append('theory/qmc/cascade_plot_2/aw_tot.dat')
    if scope=='full':folders.extend(('theory/qmc/','experiment/choi2021natphys/','experiment/zhang2026/','experiment/hu2025/'))
    paths={}
    for s in (HERE/'DATA.sha256').read_text().splitlines():
        h,p=s.split('  ',1)
        require(not Path(p).is_absolute() and '..' not in Path(p).parts,'Unsafe input path')
        if p.startswith('experiment/'):
            require(p.endswith(('.npz','/meta.json')),'Only maps and reduced metadata belong in the fitting view')
        if p.startswith(tuple(folders)):
            require(p not in paths,'Duplicate data path')
            paths[p]=h
    if 'pseudo/' in folders:
        require(sum(p.startswith('pseudo/test/') for p in paths)==1200,'Incomplete test inventory')
    return paths


def redact(path):
    meta=json.loads(path.read_text())
    row={k:meta[k] for k in ('id','doi','data_doi','licence','layout') if k in meta}
    keys={'temperature_K','setpoint','lockin','gate_to_filling','site','field_T','units','file','arrays'}
    row['panels']={k:{field:v for field,v in d.items() if field in keys} for k,d in meta.get('panels',{}).items()}
    text=json.dumps(row,indent=2,ensure_ascii=False)
    require(not re.search(r'twist_angle|[0-9]\s*deg\b|[0-9]°',text,re.I),'Angle-like field in reduced metadata')
    return text+'\n'


def prepare(source,dest,scope,download):
    entries=inventory(scope)
    if download:
        from huggingface_hub import snapshot_download
        if source.exists() and not source.is_dir():raise ValueError(source)
        missing=[s for s,h in entries.items() if not (source/s).is_file() or sha(source/s)!=h]
        if missing:
            snapshot_download(repo_id=SOURCE,repo_type='dataset',revision=REV,allow_patterns=missing,
                              local_dir=source,max_workers=4,token=False)
    for name,h in entries.items():
        src=source/name
        if not src.is_file():raise FileNotFoundError(f'Missing {name}. Specify --data or run with --download.')
        require(sha(src)==h,f'Unexpected contents in {name}. Use the original pinned revision in a fresh directory, before redaction.')
    dest.mkdir(parents=True,exist_ok=False)
    for name,h in entries.items():
        src=source/name
        to=dest/name
        to.parent.mkdir(exist_ok=True,parents=True)
        if name.startswith('experiment/') and name.endswith('/meta.json'):
            to.write_text(redact(src))
            require(sha(src)==h,f'Input metadata changed during preparation of {name}.')
        else:
            shutil.copyfile(src,to)
            require(sha(to)==h,f'Input changed or failed to copy correctly at {name}.')
    # Quarantine development labels until after both scored predictions exist.
    ans=dest/'pseudo/dev/answers.csv'
    if ans.exists():ans.rename(dest.parent/'dev_answers.csv')
    print(f'Authenticated {len(entries)} pinned input files. Angle fields removed from the fitting view.',flush=True)


def check_table(out,reference,expected):
    require(sha(reference)==expected,'Reference CSV has been changed')
    if sha(out)!=expected:
        a=list(csv.reader(out.open()));b=list(csv.reader(reference.open()))
        bad=[n for n,(x,y) in enumerate(zip(a,b),1) if x!=y]
        raise RuntimeError(f'{out} differs from the reference at rows {bad[:8]} ({len(a)} vs {len(b)} lines)')
    print(f'{out.name} reproduced byte for byte, sha256 {expected}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=['scored','real','both','prepare'],default='scored')
    parser.add_argument('--data',type=Path,help='Existing unmodified dataset root (defaults to CASCADE_HUNTERS_DATA)')
    parser.add_argument('--download',action='store_true',help='Obtain the pinned public files in a separate cache')
    parser.add_argument('--cache',type=Path,default=HERE/'work'/'data-1f0c22f')
    parser.add_argument('--out',type=Path,required=True,help='New folder for inputs and checks')
    parser.add_argument('--devices',default='cpu',help='Real panels only, e.g. 0 or 0,1,2,3. Default CPU')
    parser.add_argument('--workers',type=int,default=2)
    a=parser.parse_args()
    if a.workers<1:parser.error('Use at least one worker')
    if not a.download and a.data is None and not os.getenv('CASCADE_HUNTERS_DATA'):
        parser.error('Supply --data, CASCADE_HUNTERS_DATA, or --download')
    if a.data is not None and a.download:parser.error('Use --cache for downloads or --data for local inputs')
    if a.devices!='cpu' and not re.fullmatch(r'[0-9]+(,[0-9]+)*',a.devices):parser.error('Invalid device list')
    src=a.cache if a.download else a.data or Path(os.environ['CASCADE_HUNTERS_DATA'])
    if a.out.exists():parser.error('Choose an output path that does not exist')
    out=a.out.resolve()
    data=out/'inputs'
    frozen=json.loads((HERE/'FREEZE.json').read_text())
    require(frozen['data_revision']==REV,'Wrong dataset revision')
    for s,h in frozen['v1.1']['sha256'].items():require(sha(HERE/s)==h,f'{s} differs from the frozen source')
    prepare(src.expanduser().resolve(),data,a.task if a.task!='prepare' else 'full',a.download)
    env=dict(os.environ,CASCADE_HUNTERS_DATA=str(data),HF_HUB_OFFLINE='1',PYTHONHASHSEED='0',
             PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             NUMBA_CACHE_DIR=str(out/'numba'))
    def run(cmd,*argv):
        subprocess.run([sys.executable,str(HERE/cmd),*map(str,argv)],cwd=HERE,env=env,check=True)
    if a.task=='prepare':
        (out/'dev_answers.csv').rename(data/'pseudo/dev/answers.csv')
        print('Reduced data root',data)
        return
    if a.task in ('scored','both'):
        for split,name in [('test','predictions'),('dev','dev_predictions')]:
            fits=out/(split+'_fits.json')
            path=out/(name+'.csv')
            run('scripts/fit_split.py','--split',split,'--workers',a.workers,'--out',fits)
            run('scripts/predict.py','--fits',fits,'--split',split,'--out',path,'--summary',out/(split+'_posterior.json'))
            check_table(path,HERE/'results'/path.name,frozen['v1.1'][name+'_sha256'])
        (out/'dev_answers.csv').rename(data/'pseudo/dev/answers.csv')
        run('audit/csv_check.py',out/'dev_predictions.csv',out/'predictions.csv',out/'verified.json')
    if a.task in ('real','both'):
        run('scripts/real_table.py','--out',out,'--devices',a.devices)
        check_table(out/'real_predictions.csv',HERE/'real_predictions.csv',
                    '13e1ac60f066a090c76c7d51150d3fc9a5c4aa0119c2597ac8c0878771663327')
    print('The private test labels are unavailable. No official score was calculated.')


if __name__=='__main__':main()
