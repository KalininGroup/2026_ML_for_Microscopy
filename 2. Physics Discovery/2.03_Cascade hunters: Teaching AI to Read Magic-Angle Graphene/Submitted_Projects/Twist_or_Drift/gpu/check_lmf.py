"""Numerical validation and timing against both upstream CPU solvers."""
import argparse,sys,os,time,json,datetime
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser()
ap.add_argument('--solver',required=True,type=Path)
ap.add_argument('--device',type=int,default=0)
ap.add_argument('--out',type=Path,required=True)
ap.add_argument('--state',type=Path)
ap.add_argument('--iterations',type=int,default=4)
args=ap.parse_args()
sys.path.insert(0,str(args.solver.resolve()/'src'))
import cupy as cp
cp.cuda.Device(args.device).use()
import thf,dmft_ipt,ipt
import lmf_gpu as gpu
from lattice import Lattice as Ref
def run():
    report=dict(gpu=cp.cuda.runtime.getDeviceProperties(args.device)['name'].decode(),time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                theta=thf.THETA,gamma=thf.GAMMA,tests=[])
    for sample,wmax,backend in [(2,21.,'numpy'),(6,300.,'numba')]:
        ks,weights=thf.sample_BZ_direct(sample)
        w=ipt.grid(wmax,.25)
        init=(ks,weights,thf.SBhamiltonian(),w,1./(thf.KB*11.6))
        cpu=Ref(*init)
        cpu.nproc=int(os.getenv('IPT_NPROC','2')) if backend=='numba' else 1
        cpu.backend=backend
        gpu_obj=gpu.FastLattice(*init)
        cases=[]
        for filling in [-1.25,0.,1.7]:
            mf=thf.mean_field_terms(thf.symmetric_dm(filling),'up')
            cases.append((filling*34,filling/8+.5,mf,120./(w+4.3j)-.03j))
        if args.state and backend=='numba':
            with np.load(args.state,allow_pickle=False) as data:
                assert np.allclose(w,data['w'])
                dm=data['dm'];mf=thf.mean_field_terms(dict(up=dm,down=dm),'up')
                cases.append((float(data['mu']),float(data['nf']),mf,data['sig']))
        for number,(mu,n,mf,sig) in enumerate(cases):
            expected=cpu.green_sum(mu,sig,mf,n)
            actual=gpu_obj.green_sum(mu,sig,mf,n)
            params=gpu_obj.params(sig,mf,n)
            tr=gpu_obj.filling(mu,params)
            gap={k:float(np.max(np.abs(expected[k]-actual[k]))) for k in ('dm','Gf','Gloc','nf','nu')}
            gap['trace']=float(abs(tr-expected['nu']))
            print(backend,number,gap,flush=True)
            assert max(gap.values())<5e-9
            report['tests'].append(dict(backend=backend,case=number,errors=gap))
        if backend=='numba':
            timings={}
            for name,fn in [('cpu',lambda:cpu.green_sum(mu,sig,mf,n,full_c=False)),('gpu',lambda:gpu_obj.green_sum(mu,sig,mf,n)),('trace',lambda:gpu_obj.filling(mu,params))]:
                vals=[]
                for _ in range(args.iterations):
                    start=time.perf_counter();fn();vals.append(time.perf_counter()-start)
                timings[name]=vals
            report['timings_s']=timings
            print('seconds', {k:float(np.median(v)) for k,v in timings.items()},flush=True)
            print('kernels',gpu_obj.mat.attributes,flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':run()
