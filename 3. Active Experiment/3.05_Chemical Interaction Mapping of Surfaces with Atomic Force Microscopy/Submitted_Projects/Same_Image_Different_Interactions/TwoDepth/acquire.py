"""Run a NEW matched four-session simulation in a new directory. Never overwrites a capture."""
from time import perf_counter_ns as tick
begin=tick()
import os,sys,subprocess,tempfile,platform,traceback
from pathlib import Path
from receipt import BASE,ORDER,SIGNS,read,save,sha,utc,check_inputs,adjudicate,summarize,seal
from native_reader import ARCHIVE

def main():
    assert sys.version_info>=(3,11) and __debug__
    vendor=Path(sys.argv[1]).resolve()
    result=Path(sys.argv[2]).resolve()
    assert sha(vendor)==ARCHIVE
    result.mkdir(mode=0o700,parents=False,exist_ok=False)
    t=dict(started_utc=utc(),host_ns={},validation_ns={},lock=sha(BASE/'LOCK.json'),
           release_sha256=sha(vendor),order=ORDER,python=platform.python_version())
    failed=[]
    try:
        pre=check_inputs()
        from prepare import construct
        import h5py,numpy,scipy,importlib.metadata
        t.update(h5py=h5py.__version__,numpy=numpy.__version__,scipy=scipy.__version__,
            matplotlib=importlib.metadata.version('matplotlib'))
        with tempfile.TemporaryDirectory()as td:
            root=Path(td)
            inputs=construct(root)
            assert inputs==pre['tables'], 'input qualification mismatch'
            save(result/'inputs.json',inputs)
            t['batch_preparation_ns']=tick()-begin
            for key in ORDER:
                launch=tick()
                slot,arm=key.split('-')
                sub=result/key
                sub.mkdir()
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                         MPLCONFIGDIR=str(root/('cache-'+key)))
                call=[sys.executable,'-B',str(BASE/'collect.py'),str(vendor),str(root/(slot+'.h5')),arm,str(sub)]
                a=subprocess.run(call,cwd=BASE,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                t['host_ns'][key]=tick()-launch
                if a.returncode:
                    failed.append((key,a.returncode))
                    sys.stderr.buffer.write(a.stderr)
                else:
                    assert not a.stdout
        t['failed_sessions']=failed
        if failed:
            raise RuntimeError('Retain recorded failures and withhold.')
        files=[f for key in ORDER for f in (result/key).iterdir()]
        save(result/'blind-seal.json',dict(utc=utc(),files=seal(result,files)))
        rows={}
        for key in ORDER:
            s=tick()
            rows[key]=adjudicate(result,key)
            t['validation_ns'][key]=tick()-s
        out=summarize(rows)
        save(result/'decisions.json',out)
        print('Complete. Joint acceptance:',out['accept'])
    finally:
        t.update(finished_utc=utc(),batch_through_grading_ns=tick()-begin)
        save(result/'timing.json',t)
        save(result/'seal.json',seal(result,[p for p in result.rglob('*')if p.is_file()]))
if __name__=='__main__':
    main()
