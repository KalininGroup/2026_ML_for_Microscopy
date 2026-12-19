"""Recover a completed prefix of the pinned, unmodified tbg-ipt 0:.1:4 CPU run.

Replay the first-attempt RNG draws. Attempts 1 and 2 have private streams.
Reject prefixes with an exception on the first attempt because the number of
draws consumed then cannot be recovered from saved histories. Never replace
a completed state. --verify-at writes elsewhere and requires exact equality.
"""
from pathlib import Path
import sys,os,runpy,json,argparse,hashlib,time,numpy as np
from sweep_extension import pack,clock
p=argparse.ArgumentParser()
p.add_argument('--solver',required=True,type=Path)
p.add_argument('--folder',required=True,type=Path)
p.add_argument('--threads',type=int,required=True)
p.add_argument('--verify-at',type=int)
p.add_argument('--output',type=Path)
p.add_argument('--stop',type=int,default=40)
a=p.parse_args()
folder=a.folder.resolve();solver=a.solver.resolve()
params=folder/'params.json'
d=json.loads(params.read_text())
assert d['point']['xi_nm']==10
os.environ.update(IPT_PARAMS=str(params),IPT_NPROC=str(a.threads),IPT_TERMS='lmf')
for key in ('IPT_U','IPT_U2','IPT_T0'):os.environ.pop(key,None)
sys.path.insert(0,str(solver/'src'))
import dmft_ipt
src=(solver/'src'/'dmft_ipt.py').read_text()
assert 'rng = np.random.default_rng(1)' in src and src.count('gen.uniform')==1
def name(k):return 'nu_%+.2f.npz'%(k/10.)
ff=sorted((folder/'states').glob('nu_*.npz'))
assert [f.name for f in ff]==[name(i) for i in range(len(ff))]
verify=a.verify_at is not None
start=a.verify_at if verify else len(ff)
stop=a.verify_at if verify else a.stop
assert 0<start<=stop<=40
if verify:
    assert a.output and a.output.resolve()!=folder and start<len(ff)
    target=a.output.resolve()
    target.mkdir(exist_ok=True,parents=True)
else:
    target=folder
assert not (target/'states'/name(start)).exists()
trace=(folder/'progress.log').read_text()
count=0;rows=[]
for k,h in enumerate(ff[:start]):
    x='nu %+.2f:'%(k/10.)
    lines=[line.strip() for line in trace.splitlines() if line.strip().startswith(x)]
    assert not any('attempt 0 failed' in s for s in lines),(h,lines)
    with np.load(h,allow_pickle=False) as rec:
        assert np.isclose(rec['T'],11.6) and int(rec['sample_len'])==6
        assert json.loads(str(rec['params_json']))['thf']==d['thf']
        it=len(rec['hist'])
        assert it==round(rec['hist'][-1][0])
        attempts=int(rec['attempt'])
        if attempts>0:assert any('attempt 0 not converged' in s for s in lines)
        draws=100 if attempts>0 else it
        assert 1<=draws<=100
        assert any((' it %d att %d '%(it,attempts)) in s for s in lines)
        count+=draws
        rows.append(dict(k=k,it=it,attempt=attempts,draws=draws,sha256=hashlib.sha256(h.read_bytes()).hexdigest()))
dmft_ipt.rng.uniform(.05,.2,count)
assert dmft_ipt.rng.bit_generator.state['bit_generator']=='PCG64'
R=dict(time=clock(),prefix=rows,count=count,start=start,stop=stop,verify_only=verify,threads=a.threads)
(target/('resume_%02d.json'%start)).write_text(json.dumps(R,indent=2)+'\n')
print(clock(),start,stop,count,flush=True)
script=solver/'src'/'sweep.py'
sys.argv=[str(script),'--start',str(start/10.),'--stop',str(stop/10.),'--step','0.1','--T','11.6','--sample_len','6',
          '--maxit','200','--dir',str(target/'states'),'--seed',str(ff[start-1])]
import contextlib
with (target/'progress.log').open('a') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
    runpy.run_path(str(script),run_name='__main__')
if verify:
    with np.load(ff[start],allow_pickle=False) as old,np.load(target/'states'/name(start),allow_pickle=False) as new:
        assert set(old)==set(new)
        for key in old:np.testing.assert_array_equal(old[key],new[key],err_msg=key)
    print(clock(),'verified bitwise',start,count)
    (target/'passed.json').write_text(json.dumps(dict(prefix=start,rng_count=count,all_arrays_identical=True,time=clock()))+'\n')
elif stop==40:pack(folder,d['point']['theta'],d['point']['eps'],d['point']['w0w1'],11.6)
