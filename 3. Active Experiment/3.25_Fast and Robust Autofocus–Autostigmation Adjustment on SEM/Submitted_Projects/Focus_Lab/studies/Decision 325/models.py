from partial import *
from concurrent.futures import ProcessPoolExecutor
import joblib
def task(f):
    clf,metadata=fit('date',f['fold'],f['train'])
    filename=D/'fits'/('date'+str(f['fold'])+'.joblib')
    joblib.dump(clf,filename,compress=2)
    metadata['sha']=proof(filename)
    filename.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
    print(metadata['fold'],metadata['nodes'],flush=True)
def cached(f):
    filename=D/'fits'/('date'+str(f['fold'])+'.joblib')
    metadata=json.loads(filename.with_suffix('.json').read_text())
    assert metadata['train']==f['train'] and proof(filename)==metadata['sha']
    return joblib.load(filename),metadata
if __name__=='__main__':
    (D/'fits').mkdir()
    with ProcessPoolExecutor(3)as pool:list(pool.map(task,groups()['date']))

