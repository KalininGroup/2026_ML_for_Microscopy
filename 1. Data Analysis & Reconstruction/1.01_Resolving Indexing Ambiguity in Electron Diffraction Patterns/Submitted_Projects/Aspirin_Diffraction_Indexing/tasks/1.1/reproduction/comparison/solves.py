import os, sys, contextlib, multiprocessing, datetime
from inputs import *
sys.path.insert(0,str(orig/'solve'))
import solve

def run_seed(job):
    path,d,seed=job
    d.mkdir(parents=True,exist_ok=True)
    with (d/'stdout.log').open('w') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
        summary=solve.run(str(path),list(G.CELL),str(d),tries=1,seed=seed)
    return path.name,seed,summary['n_full_molecule']

def run(out):
    jobs=[]; seen={}
    for path in sorted((out/'tables').glob('*/*/*.csv')):
        h=sha(path)
        if h in seen: continue
        seen[h]=str(path.relative_to(out))
        for seed in range(1,17):
            jobs.append((path,out/'models'/h/f'seed-{seed:02}',seed))
    dump(out/'solver_tables.json',seen)
    with multiprocessing.Pool(int(os.environ.get('NPROC','18'))) as pool:
        for i,r in enumerate(pool.imap_unordered(run_seed,jobs,chunksize=1)):
            if (i+1)%16==0: print('completed',i+1,'of',len(jobs),flush=True)
    files={}
    for path in sorted(list((out/'tables').rglob('*.csv'))+list((out/'models').rglob('*.cif'))+list((out/'models').rglob('solve_summary.json'))):
        files[str(path.relative_to(out))]=sha(path)
    dump(out/'FREEZE.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=files))
    print('frozen',len(files),'artifacts',flush=True)

if __name__=='__main__': run(Path(sys.argv[1]).resolve())
