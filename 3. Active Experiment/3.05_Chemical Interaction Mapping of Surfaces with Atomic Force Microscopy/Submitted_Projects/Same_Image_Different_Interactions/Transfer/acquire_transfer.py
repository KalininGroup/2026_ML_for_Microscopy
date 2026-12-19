"""Exactly one new ten-session panel per invocation. Requires an unused record directory."""
from time import perf_counter_ns as tick
start=tick()
import sys,subprocess,tempfile,platform,os,importlib.metadata
from pathlib import Path
from judge import (ROOT,ORDER,SLOTS,header,read,save,utc,digest,seal,rawfiles,
                   check_truth,matched_grade,summarize)


def main():
    assert sys.version_info>=(3,11) and __debug__
    before=utc()
    vendor=Path(sys.argv[1]).resolve()
    out=Path(sys.argv[2]).resolve()
    lock,model=header()
    assert digest(vendor)==lock['vendor_sha256']
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    t=dict(utc_start=before,order=ORDER,worker_ns={},failed={},
           lock_sha256=digest(ROOT/'LOCK.json'),vendor_sha256=digest(vendor),
           python=platform.python_version(),
           libraries={k:importlib.metadata.version(k) for k in ('numpy','matplotlib','scipy','h5py')})
    try:
        from tables import write_table
        save(out/'roster.json',model)
        with tempfile.TemporaryDirectory() as tmp:
            td=Path(tmp)
            inputs={s:write_table(td/(s+'.h5'),model[s]) for s in SLOTS}
            save(out/'inputs.json',inputs)
            t['preparation_ns']=tick()-start
            for key in ORDER:
                s,arm=key.split('-')
                if not inputs[s]['admitted']:
                    t['failed'][key]='input_guard'
                    continue
                t0=tick()
                sub=out/key
                sub.mkdir()
                # The pinned R1 worker knows the arm, the table filename and its destination.
                # No case parameters or expected band are sent to the inverse.
                argv=[sys.executable,'-B',str(ROOT/'collect.py'),str(vendor),str(td/(s+'.h5')),arm,str(sub)]
                env=dict(os.environ,MPLCONFIGDIR=str(td/('cache-'+key)),OMP_NUM_THREADS='1',
                         OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                p=subprocess.run(argv,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                t['worker_ns'][key]=tick()-t0
                if p.returncode!=0 or p.stdout:
                    t['failed'][key]='worker status '+str(p.returncode)
                    sys.stderr.buffer.write(p.stderr)
        # Commit all ordinary decisions before calculating any work truth or applying
        # the separate analytic receiver veto.
        save(out/'forecast-seal.json',dict(utc=utc(),files=seal(out,rawfiles(out))))
        t['through_forecasts_ns']=tick()-start
        truth={s:check_truth(model[s]) for s in SLOTS}
        save(out/'truth.json',truth)
        rows={k:matched_grade(k,out,model,truth,inputs,t['failed']) for k in ORDER}
        result=summarize(truth,rows)
        save(out/'result.json',result)
        print('Joint success',result['joint_success'])
    finally:
        t['utc_finish']=utc()
        t['through_grading_ns']=tick()-start
        save(out/'timing.json',t)
        save(out/'seal.json',seal(out,[p for p in out.rglob('*') if p.is_file()]))


if __name__=='__main__':
    main()
