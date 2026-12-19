"""Reproduce the four new midpoint sweeps using a local, pinned checkout of tbg-ipt."""
import argparse, csv, datetime, json, os, subprocess, sys
from pathlib import Path
import numpy as np
from cascade_hunters.params import write_params

def clock():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def pack(folder,theta,eps,r,T):
    files=sorted((folder/'states').glob('nu_*.npz'))
    spectra=[]; diagnostics=[]; w=None
    for f in files:
        with np.load(f,allow_pickle=False) as data:
            nu=round(float(f.stem[3:]),3)
            ok=bool(data['converged'])
            diagnostics.append(dict(nu=nu,converged=ok,chosen_attempt=int(data['attempt']),
                                    solver_nu=float(data['nu']),mu_meV=float(data['mu']),nf=float(data['nf']),
                                    final_dsig=float(data['hist'][-1][7]),it=int(data['hist'][-1][0])))
            if ok:
                if w is None:w=data['w']
                assert np.allclose(data['w'],w) and np.isclose(data['T'],T)
                G=data['Gloc']
                spectra.append((nu,-G[:,8:].imag.sum(1)/np.pi,-G[:,:8].imag.sum(1)/np.pi))
    assert diagnostics and len(files)<=41
    assert np.allclose([x["nu"] for x in diagnostics],np.arange(len(files))/10.)
    terminal={}
    if len(files)<41:
        # The unmodified upstream sweep can stop with *no* saved final state.
        # Only accept a documented solver stop at the very next filling.
        # Interrupts, success with a missing file and holes inside a prefix fail.
        nu=len(files)/10.
        lines=(folder/'progress.log').read_text().splitlines()
        reason=f"nu {nu:+.2f}: all attempts failed, stopping the sweep"
        assert reason in lines, 'An unexplained incomplete sweep is not a result'
        terminal=dict(failed_without_state=nu,not_attempted=[i/10. for i in range(len(files)+1,41)])
        for k in range(len(files),41):
            diagnostics.append(dict(nu=k/10.,converged=False))
    with (folder/'convergence.csv').open('w',newline='') as dst:
        wr=csv.DictWriter(dst,fieldnames=diagnostics[0].keys());wr.writeheader();wr.writerows(diagnostics)
    assert len(diagnostics)==41 and np.allclose([x['nu'] for x in diagnostics],np.arange(41)/10)
    nu,Af,Ac=map(np.asarray,zip(*spectra))
    assert np.isfinite(Af).all() and np.isfinite(Ac).all()
    np.savez_compressed(folder/'spectrum.npz',nu=nu,w=w,Af=Af,Ac=Ac)
    failure=[r['nu'] for r in diagnostics if not r['converged']]
    report=dict(theta=theta,eps=eps,w0w1=r,T=T,retained=len(spectra),excluded=failure,finished=clock(),**terminal)
    (folder/'finished.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--solver',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--angles',type=float,nargs='+',default=[1.03,1.07,1.01,1.09])
    parser.add_argument('--eps',type=float,default=6.)
    parser.add_argument('--ratio',type=float,default=.8)
    parser.add_argument('--temperature',type=float,default=11.6)
    a=parser.parse_args()
    for theta in a.angles:
        folder=a.out.resolve()/('theta_%03d'%round(theta*100))
        folder.mkdir(exist_ok=True,parents=True)
        if (folder/'finished.json').exists():
            d=json.loads((folder/'finished.json').read_text())
            assert (d['theta'],d['eps'],d['w0w1'],d['T'])==(theta,a.eps,a.ratio,a.temperature)
            continue
        path=folder/'params.json'
        P=write_params(str(path),theta=theta,eps=a.eps,w0w1=a.ratio)
        env=dict(os.environ,IPT_NPROC=str(a.threads),IPT_TERMS='lmf',IPT_PARAMS=str(path),
                 OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        print(clock(),P['point'],flush=True)
        cmd=[sys.executable,'-u',str(a.solver.resolve()/'src/sweep.py'),'--start','0','--stop','4','--step','0.1',
             '--T',str(a.temperature),'--sample_len','6','--maxit','200','--dir',str(folder/'states')]
        with (folder/'progress.log').open('w') as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        pack(folder,theta,a.eps,a.ratio,a.temperature)
if __name__=='__main__':main()
