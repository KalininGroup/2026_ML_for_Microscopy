"""Rebuild one date-held-out network and one optical alignment without changing saved files."""
from pathlib import Path
import sys,os,tempfile
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'code'))
for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[env]='1'
import learn,train_stop,angular
import numpy as np,json
v=sys.argv[1]if len(sys.argv)>1 else 'vol_17'
assert v in learn.VOLS
fold=next(f for f in learn.groups()['date']if v in f['val'])
original=learn.load(v,'date','full',325)
with tempfile.TemporaryDirectory()as d:
    learn.ROOT=Path(d)
    (learn.ROOT/'weights').mkdir()
    print(learn.fit(('date',fold,'full',325)))
    new=learn.load(v,'date','full',325)
    for k in ('mu','sd','W0','W1','W2','b0','b1','b2'):
        np.testing.assert_allclose(original[k],new[k],rtol=1e-5,atol=1e-6)
    train_stop.JOB=Path(d)
    (train_stop.JOB/'trust').mkdir()
    print(train_stop.build(('date',fold)))
    with np.load(root/'data/efficiency-v1/trust'/('date'+str(fold['fold'])+'.npz'))as saved:
        actual=train_stop.trust_model(v,'date')
        for k in ('threshold','feature','value'):np.testing.assert_allclose(actual[k],saved[k],atol=1.e-9)
    angular.W=Path(d)
    angular.build()
    ref=json.loads((root/'code/align.json').read_text())
    rebuilt=json.loads((Path(d)/'align.json').read_text())
    for s,vols in ref.items():
        for u in vols:np.testing.assert_allclose(vols[u],rebuilt[s][u],atol=1.e-10)
    print('Network, stopping model and all orientation fits match')

