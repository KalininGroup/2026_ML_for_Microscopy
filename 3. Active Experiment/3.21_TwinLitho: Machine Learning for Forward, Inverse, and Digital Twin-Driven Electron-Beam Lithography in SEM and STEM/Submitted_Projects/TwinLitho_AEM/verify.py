"""Check the submitted dose maps against the benchmark and replay a v2 export."""
import csv,json
import numpy as np
from twinlitho import Process,TwinLitho,geometry,metrics
import twinlitho_workflows as v
from pathlib import Path
def read(name):
    with open(name,newline='') as f:return list(csv.DictReader(f))
rows=read('benchmark.csv')
ref=read('baseline.csv')
key=lambda r:(r['split'],r['family'],r['seed'])
assert list(rows[0])==list(ref[0]) and len(rows)==32
assert {key(r) for r in rows}=={key(r) for r in ref}
plans=np.load('plans.npz')
assert len(plans.files)==20
for r in rows:
    split,f,i=key(r)
    d=plans[f+'_'+i]
    assert d.shape==(80,80) and np.isfinite(d).all() and d.min()>=0 and d.max()<=4
    p=Process(dx=4,dy=0,gain=.87,core=1.35) if split=='Process shift' else Process(dx=2,dy=-1)
    scores=metrics(TwinLitho(p).forward(d)>=1,geometry(f,int(i)),.5)
    for k,value in dict(scores,mean_dose=d.mean()).items():
        assert np.isclose(value,float(r[k]),equal_nan=True)
# Restore just the four virtual inputs when using a flat GitHub checkout.
from zipfile import ZipFile
for mode in ['SEM','STEM']:
    for ext in ['json','csv']:
        src = Path('trade') / (mode + '_bowtie.' + ext)
        if not src.exists():
            src.parent.mkdir(exist_ok=True)
            with ZipFile('TwinLitho_AEM_TU_Darmstadt.zip') as archive:
                src.write_bytes(archive.read(src.as_posix()))
    path=Path('trade')/(mode+'_bowtie.json')
    s,t,d=v.load_result(path)
    saved=json.loads(path.read_text())
    forward=v.run('forward',s,target=t,dose=d)
    v.save_json(path.with_name(mode+'_forward.json'),forward)
    assert np.isclose(forward['scores'][0][0],saved['scores'][0][0])
    replay=v.run('drive',s,target=t,dose=d)
    assert replay['recipe']['virtual_only'] and replay['developed']==saved['developed']
    assert np.allclose(replay['delivered_dose'],saved['delivered_dose'])
    assert len(read(path.with_suffix('.csv')))==len(replay['recipe']['commands'])
print('Verified all 32 scores, 20 plans and both virtual bowtie replays.')
