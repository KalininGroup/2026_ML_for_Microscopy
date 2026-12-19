"""Record immutable evaluation inputs, without machine-specific absolute paths."""
import hashlib,json,os,sys,datetime
from signals import WORK,UP,DATA,VOLS,HERE
from pathlib import Path
from importlib.metadata import version
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def manifest():
    files={p.name:sha(p) for p in (HERE/f for f in ['signals.py','controller.py','replay.py','run.py',
           'standard.py','lock.py','starts.csv','plan.json','Protocol.md','analyze.py','spectrum.py'])}
    for path in ['configs/folds_cv5.json','sem_fastgym/data/oob_beam_fits_v1.json','sem_fastgym/oob_synth.py',
                 'sem_fastgym/features.py','sem_fastgym/gym_env.py','sem_fastgym/simulator.py',
                 'baselines/episode.py','baselines/methods.py','baselines/tables.py']:
        files['upstream/'+path]=sha(UP/path)
    files['volumes.csv']=sha(DATA/'volumes.csv')
    for v in VOLS:
        files[v]=sha(DATA/v/'dataset_labels.csv')
    return files

def verify():
    assert __debug__
    ref=json.loads((HERE/'protocol.lock.json').read_text())
    actual=manifest()
    if actual!=ref['inputs']:
        raise RuntimeError([k for k in actual if actual[k]!=ref['inputs'].get(k)])
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        assert not any((WORK/d).exists() for d in ['runs','standard','models'])
        lock=dict(at=datetime.datetime.now().astimezone().isoformat(),inputs=manifest(),
                   environment={m:version(m) for m in ['numpy','scipy','scikit-learn','opencv-python','gymnasium','pandas']})
        with open(HERE/'protocol.lock.json','x') as out:json.dump(lock,out,indent=2)
    verify()
    print('Protocol verified')

