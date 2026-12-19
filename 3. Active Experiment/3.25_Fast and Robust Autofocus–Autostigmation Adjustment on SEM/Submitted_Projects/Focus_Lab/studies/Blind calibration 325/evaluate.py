from environment import *
from calibration import policy
from concurrent.futures import ProcessPoolExecutor,as_completed
import time, csv, gzip,random,datetime
ARMS=['agreement','flip','auto','plain','sham','negated']
def starts():
    p=list(itertools.product([-2,2],repeat=3))+list(itertools.product([-1,1],repeat=3))
    # Add mixed signed offsets to avoid making the axes perfectly correlated in absolute magnitude.
    g=random.Random(3425)
    for signs in itertools.product([-1,1],repeat=3):
        lengths=g.choice([(1,1,2),(1,2,1),(2,1,1),(1,2,2),(2,1,2),(2,2,1)])
        p.append(tuple(i*j for i,j in zip(signs,lengths)))
    return p
def hashes():
    source=[D/name for name in ['Protocol.md','environment.py','evaluate.py','calibration.py','test.py','report.py','verify.py','screen.py','screen.csv','Independent.md','Cross.md','A.md','Critique.md']]
    source += sorted((P/'code').glob('*.py'))+[P/'code/align.json',V/'twin.py']
    source += sorted((P/'data/incremental-v1/weights').glob('date_*_full_325.npz'))
    source += sorted(E.glob('*.py'))+[Path(os.environ['KG_UP'])/'sem_fastgym/features.py']
    return {str(p):sha(p)for p in source}
def check():
    f=json.loads((D/'frozen.json').read_text())
    assert f['hashes']==hashes() and f['arms']==ARMS and np.array_equal(f['starts'],starts())
def run_block(idx,mag):
    check();t0=time.perf_counter()
    net,mat=loadmodel()
    scene=Scene(idx,mag)
    label=scene.name+'_'+str(mag)
    folder=D/'records'
    ref=dict(field=scene.name,idx=idx,mag=mag,wd=scene.wd,sx=scene.sx,sy=scene.sy,setup_seed=771+idx,specimen_seed=scene.t.st.specimen_seed)
    with (folder/(label+'.json')).open('x')as f:json.dump(ref,f,indent=2)
    with (folder/(label+'.jsonl')).open('x')as f:
        for j,start in enumerate(starts()):
            scene.reset(j)
            for rule in ARMS:
                results=run(start,scene.get,net,mat,rule,policy)
                f.write(json.dumps(dict(field=scene.name,mag=mag,j=j,start=start,rule=rule,**results))+'\n')
            f.flush()
    with gzip.open(folder/(label+'.csv.gz'),'xt',newline='')as f:
        out=csv.writer(f)
        out.writerow(['j','i','z','x','y','seed','wd_error_um','hash']+['f'+str(i)for i in range(19)])
        for k,(seed,err,digest,features) in scene.evidence.items():out.writerow([*k,seed,err,digest,*features])
    return label,len(scene.evidence),round(time.perf_counter()-t0,1)
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        with (D/'frozen.json').open('x')as f:json.dump(dict(time=datetime.datetime.now().astimezone().isoformat(),hashes=hashes(),arms=ARMS,starts=starts()),f,indent=2)
        check()
    elif sys.argv[1]=='score':
        check()
        (D/'records').mkdir(exist_ok=False)
        with ProcessPoolExecutor(4)as pool:
            jobs=[pool.submit(run_block,idx,mag) for mag in (250000,500000) for idx in (4,5,6,7)]
            for j in as_completed(jobs):print(j.result(),flush=True)

