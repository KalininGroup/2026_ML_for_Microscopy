from acquisition_core import *
from choice import decisions
import time
from datetime import datetime
arms=['wide_plain','wide_agreement','zoom_plain','zoom_agreement','gain_plain','gain_agreement','both_plain','high_plain']
def freeze():
    items=[D/v for v in ['acquisition_core.py','choice.py','trial.py','verify.py','analysis.py','Protocol.md','A.md','Independent.md','Critique.md','Cross.md']]
    items+=[T/'basis.py',C/'environment.py',C/'calibration.py',V/'twin.py',Path(os.environ['KG_UP'])/'sem_fastgym/features.py']
    items+=list((P/'code').glob('*.py'))+[P/'code/align.json']+list((P/'data/incremental-v1/weights').glob('date_*_full_325.npz'))+list(E.glob('*.py'))+[D/'metrics.py']
    with (D/'frozen.json').open('x')as f:json.dump(dict(time=datetime.now().astimezone().isoformat(),digests={str(p):sha(p)for p in items},arms=arms,offsets=offsets(),starts=[positions(j)for j in range(2)]),f,indent=2)
    lockcheck()
    print('lock',sha(D/'frozen.json'))
def study(idx,site):
    lockcheck()
    tmp=time.perf_counter()
    scene=Field(idx,site)
    net,mat=loadmodel()
    stem=scene.name+'_'+str(site)
    records=D/'records'
    with (records/(stem+'.meta')).open('x')as f:json.dump(scene.meta,f)
    with gzip.open(records/(stem+'.csv.gz'),'xt',newline='')as f,(records/(stem+'.jsonl')).open('x')as out:
        scene.writer=csv.writer(f)
        scene.writer.writerow(['j','i','mode','z','x','y','seed','wd','sha']+['f'+str(i)for i in range(19)])
        n=0
        for j,s in enumerate(positions(site)):
            scene.j=j;scene.cache={}
            scene.acquire('wide',s,0)
            image=scene.preview.copy()
            decision=decisions(image)
            assert all(v in arms for v in decision['choices'].values())
            np.save(records/(stem+'_'+str(j)+'.npy'),image,allow_pickle=False)
            out.write(json.dumps(dict(j=j,start=s,**decision))+'\n')
            out.flush()
            # Counterfactuals share only identical pose, index and mode. Each selected path pays its own preview.
            for arm in arms:
                r=navigate(arm,s,scene.acquire,net,mat)
                out.write(json.dumps(dict(j=j,start=s,arm=arm,**r))+'\n')
            out.flush()
            n+=len(scene.cache)
    return stem,n,round(time.perf_counter()-tmp,1)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    if sys.argv[1]=='score':
        lockcheck()
        (D/'records').mkdir(exist_ok=False)
        with ProcessPoolExecutor(4)as pool:
            jobs=[pool.submit(study,i,s)for s in (0,1)for i in range(8)]
            for j in as_completed(jobs):print(j.result(),flush=True)

