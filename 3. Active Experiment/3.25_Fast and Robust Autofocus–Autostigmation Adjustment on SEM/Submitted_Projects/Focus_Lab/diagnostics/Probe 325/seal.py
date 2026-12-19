"""Create a one-time analysis manifest before any substituted model prediction."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paths325 import *
from lock import check as verify_original
from importlib.metadata import version
lockpath=wd/'protocol.lock.json'
names=['Protocol.md','paths325.py','prepare.py','run_pairs.py','seal.py','summarize.py','layers.py','preflight.py','audit.py']
def code_hashes():return {f:sha(wd/f)for f in names}
def existing():
    verify_original()
    assert sha(study/'protocol.lock.json')=='7a5e2b33928b90ce24de45d8da7cf0b05a47595124e1651da7ddd707ea283e51'
    gate=json.loads((study/'results/gate.json').read_bytes())
    assert gate['lock']==sha(study/'protocol.lock.json')
    cached={v:sha(cache/(v+'.npz')) for v in views}
    assert gate['cache']==cached
    files=[study/f for f in ('protocol.lock.json','results/gate.json','results/selected.csv','native_check.py','analyze.py','posthoc.py')]
    files+=list((study/'results/episodes').glob('vol_*.npz'))
    assert len(files)==46
    assert {r['volume_id']:r['acquired_date'] for r in csvin(raw/'volumes.csv')}==day
    prior={str(f.relative_to(repo).as_posix()):sha(f)for f in sorted(files)}
    prior['data_volumes_csv']=sha(raw/'volumes.csv')
    return prior
def inputs_hashes():
    hashes={};warn=[]
    for v in views:
        sub=inputs/v
        a=json.loads((sub/'audit.json').read_bytes())
        assert (a['volume'],a['date'],a['width'],a['starts'])==(v,day[v],width(v),len(start_list(v)))
        assert a['outer_read_count']==0 and a['exclude_outer'] and a['fit_n']==(width(v)-2)**3-1
        assert a['source_hash']==sha(source/'sem_fastgym/oob_synth.py')
        assert set(a['input_hashes'])=={'recorded.csv','rendered.csv','inner.npz','probes.npz'}
        hashes[v+'/audit.json']=sha(sub/'audit.json')
        if not a['optimizer']['success']:warn.append(v)
        for n,k in a['input_hashes'].items():
            assert sha(sub/n)==k
            hashes[v+'/'+n]=k
        r=csvin(sub/'recorded.csv');t=csvin(sub/'rendered.csv')
        h=width(v)//2
        record={tuple(int(u[j])for j in 'zxy'):u['sha256']for u in r}
        assert len(r)==len(record)==width(v)**3 and len(t)==len(start_list(v))*len(draws)
        assert all(u['role']==('reference' if not any(z) else 'excluded' if max(map(abs,z))==h else 'fit')
                   for u,z in zip(r,record))
        inner=synth.GridFit.from_npz(sub/'inner.npz')
        assert inner.exclude_outer and inner.n_images==(width(v)-2)**3-1
        with np.load(sub/'probes.npz',allow_pickle=False) as pack:
            assert pack['starts'].tolist()==[list(x)for x in start_list(v)] and pack['draws'].tolist()==list(draws)
            keys=pack['sha256']
            assert np.isfinite(pack['features']).all()
        for i,u in enumerate(t):
            k,d=divmod(i,len(draws))
            q=start_list(v)[k];z,x,y=q;target=(h if z>0 else -h,x,y)
            assert tuple(int(u[j])for j in 'zxy')==q
            assert int(u['index'])==k and int(u['draw'])==d and int(u['outward_z'])==target[0]
            assert u['start_sha']==record[q] and u['real_sha']==record[target]
            assert u['sim_sha']==keys[k,d].decode() and int(u['seed'])==synth._seed(v,target,q,d,True)
    return hashes,warn
def check():
    d=json.loads(lockpath.read_bytes())
    assert code_hashes()==d['code']
    assert existing()==d['parent_hashes']
    assert inputs_hashes()==(d['inputs'],d['nonconverged'])
    return d
if __name__=='__main__':
    if 'check' in sys.argv:
        check();print('Analysis lock verified',sha(lockpath))
    else:
        assert not lockpath.exists() and not results.exists()
        from preflight import tests
        tests()
        prev=existing();hashes,bad=inputs_hashes()
        d=dict(locked_at=stamp(),code=code_hashes(),inputs=hashes,nonconverged=bad,parent='441d0c1bc376532ff636b75b28975a170dfa7030',parent_hashes=prev,
               python=sys.version.split()[0],versions={n:version(n)for n in ('numpy','opencv-python','scipy','scikit-learn')},
               count=3424,draws=list(draws),primary_draw=0,controller_seed=325,acquisition_cap=25,
               schedule=['multiH','hybrid'],minimum_absolute_effect=0.1,minimum_dates=6,leave_one_date_out=True)
        with lockpath.open('x',encoding='utf8')as f:json.dump(d,f,indent=2,allow_nan=False)
        print(d['locked_at'],'Lock',sha(lockpath),'nonconverged:',bad)

