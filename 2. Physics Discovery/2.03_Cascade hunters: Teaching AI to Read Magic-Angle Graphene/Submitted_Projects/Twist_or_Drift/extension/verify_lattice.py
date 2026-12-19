"""Reevaluate every converged GPU solution with the upstream CPU lattice at fixed inputs.

This checks the final evaluation, not identity of the nonlinear trajectory.
The archived convergence flag and filling error are separate requirements.
"""
import os,json,argparse,sys,subprocess
from pathlib import Path
import numpy as np

def verify(folder,solver,threads):
    path=folder/'params.json'
    os.environ.update(IPT_PARAMS=str(path.resolve()),IPT_TERMS='lmf',IPT_NPROC=str(threads),IPT_BACKEND='numba')
    for key in ('IPT_U','IPT_U2','IPT_T0'):os.environ.pop(key,None)
    sys.path.insert(0,str(solver.resolve()/'src'))
    import thf,lattice
    rows=[];lat=None
    P=json.loads(path.read_text())
    for f in sorted((folder/'states').glob('nu_*.npz')):
        with np.load(f,allow_pickle=False) as state:
            assert json.loads(str(state['params_json']))['thf']==P['thf']
            if not bool(state['converged']):continue
            if lat is None:
                ks,wk=thf.sample_BZ_direct(int(state['sample_len']))
                lat=lattice.Lattice(ks,wk,thf.SBhamiltonian(),state['w'],float(state['beta']),float(state['gamma_c']))
            dm=state['dm']
            H=thf.mean_field_terms({'up':dm,'down':dm},'up')
            r=lat.green_sum(float(state['mu']),state['sig'],H,float(state['nf']),full_c=True)
            nu=float(f.stem[3:])
            row={'nu':nu,'filling_error':abs(float(state['nu'])-nu),'dsig':float(state['hist'][-1][7]),'ddm':float(state['hist'][-1][8])}
            for k in ('Gf','Gloc','nu'):row[k+'_error']=float(np.max(np.abs(r[k]-state[k])))
            assert row['dsig']<.005 and row['ddm']<.0005
            rows.append(row)
    assert rows and len(rows)==json.loads((folder/'finished.json').read_text())['retained']
    max_dev=max(max(r[k+'_error'] for k in ('Gf','Gloc','nu')) for r in rows)
    result={'max_cpu_difference':max_dev,'states':len(rows),'rows':rows,
            'excess_filling_error':[r['nu'] for r in rows if r['filling_error']>=.0002]}
    (folder/'cpu_check.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(folder,len(rows),max_dev,result['excess_filling_error'],flush=True)
    assert max_dev<5.e-9

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--solver',type=Path,required=True)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--one',action='store_true')
    a=parser.parse_args()
    if a.one:return verify(a.input,a.solver,a.threads)
    records=[]
    for f in sorted(a.input.glob('*/finished.json')):
        folder=f.parent
        target=folder/'cpu_check.json'
        if not target.is_file():
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--one','--solver',str(a.solver),
                            '--input',str(folder),'--threads',str(a.threads)],check=True)
        record=json.loads(target.read_text())
        record.pop('rows')
        assert record['max_cpu_difference']<5.e-9
        records.append(dict(name=folder.name,**record))
    assert records
    (a.input/'verification.json').write_text(json.dumps(records,indent=2)+'\n')
    print('trajectories',len(records),'converged',sum(r['states'] for r in records),'max',max(r['max_cpu_difference'] for r in records))
if __name__=='__main__':main()
