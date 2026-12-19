"""Independent, fixed-seed tests around the two numerical solutions at 2.80."""
from restart import base,Path,subprocess,sys,ThreadPoolExecutor,os,np,json,save,argparse,FINE,N,TS,TD,tag
from solve import sha
from itertools import product
from basin_report import report
TICKS=[280 + sign*k for k in range(2,13,2) for sign in (-1,1)]
def jobs():
    # Keep both initial conditions of a pair on a single accelerator.
    for i,x in enumerate(TICKS):
        for j,c in enumerate('PQRS'):
            for d in 'UD':yield i*4+(j+i)%4,c,x,d

def worker(a):
    base(a)
    import cupy as cp
    cp.cuda.Device(a.ids[a.index]).use()
    cp.get_default_memory_pool().set_limit(size=768*2**20)
    import lmf_gpu
    lmf_gpu.enable()
    import dmft_ipt
    original=dmft_ipt.find_mu
    def fixed(*args,**kw):
        kw['tol']=1e-6
        return original(*args,**kw)
    dmft_ipt.find_mu=fixed
    src=json.loads((a.fine/'summary.json').read_text())['records']
    for i,c,x,d in jobs():
        if i%len(a.ids)!=a.index:continue
        p=a.out/tag(c,x,d)
        key=tag(c,28,d)
        assert src[key]['valid'] and src[key]['recheck']
        file=a.fine/(key+'.npz')
        if p.with_suffix('.json').is_file():
            assert json.loads(p.with_suffix('.json').read_text())['input']==sha(file)
            continue
        n,dw,eta=FINE[c]
        item=dict(condition=c,sample_len=n,mix=.12,filling=x/100.,initial=d,dw=dw,eta=eta,input=sha(file))
        try:
            r=dmft_ipt.solve(x/100.,11.6,n,seed=str(file),maxit=N,mix=.12,tol_sig=TS,tol_dm=TD,dw=dw,eta=eta,verbose=False)
        except (ValueError,RuntimeError,ArithmeticError) as e:
            item.update(converged=False,exception=type(e).__name__)
        else:
            assert np.isfinite(r['hist']).all() and np.isfinite(r['Gloc']).all()
            item.update(converged=bool(r['converged']),dsig=float(r['hist'][-1][7]),ddm=float(r['hist'][-1][8]),
                        nf=float(r['nf']),mu=float(r['mu']),iterations=len(r['hist']),filling_error=abs(float(r['nu'])-x/100.))
            np.savez_compressed(p.with_suffix('.npz'),**r)
        save(p.with_suffix('.json'),item)
        print(p.name,item['converged'],item.get('iterations'),flush=True)

def validate(a):
    base(a)
    import dmft_ipt,thf,lattice
    from thermal_analysis import normalized,tv,Library
    w=Library(names=[]).w
    records={};cache={}
    for i,c,x,d in jobs():
        k=tag(c,x,d)
        data=json.loads((a.out/(k+'.json')).read_text())
        assert data['input']==sha(a.fine/(tag(c,28,d)+'.npz'))
        records[k]=data
        data['valid']=False
        if not data['converged']:continue
        with np.load(a.out/(k+'.npz'),allow_pickle=False)as v:
            m=int(v['sample_len'])
            cell=m,len(v['w'])
            if cell not in cache:
                q,z=thf.sample_BZ_direct(m)
                cache[cell]=lattice.Lattice(q,z,thf.SBhamiltonian(),v['w'],float(v['beta']),float(v['gamma_c']))
            dm=v['dm'];sig=v['sig'];mu=float(v['mu']);nf=float(v['nf'])
            H=thf.mean_field_terms({'up':dm,'down':dm},'up')
            u=cache[cell].green_sum(mu,sig,H,nf,full_c=True)
            data['cpu_error']=max(float(np.max(abs(u[key]-v[key])))for key in ('Gf','Gloc','nu'))
            assert data['cpu_error']<5e-9 and data['dsig']<TS and data['ddm']<TD
            new=u['dm'].copy();new[8:,8:]=u['nf']*np.eye(4)
            try:
                s,_=dmft_ipt._ipt_consistent(u['Gf'],sig,mu,nf,u['nf'],v['w'],float(v['beta']),float(v['eta']),float(v['eta_s']))
            except (ValueError,RuntimeError,ArithmeticError) as e:
                data.update(recheck=False,reason=type(e).__name__)
            else:
                ds=float(np.max(abs(s-sig))/max(np.max(abs(s)),1.e-9))
                dd=float(np.max(abs(new-dm)))
                data.update(next_dsig=ds,next_ddm=dd,recheck=bool(ds<TS and dd<TD))
            data['valid']=bool(data['recheck'] and data['filling_error']<2e-6)
            A=-v['Gloc'].imag.sum(1)/np.pi
            data['profile']=normalized(np.interp(w,v['w'],A),w).tolist()
            data['fine']=normalized(A,v['w']).tolist()
    save(a.out/'trials.json',records)
    save(a.out/'summary.json',report(records))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('solver','grid','fine','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--index',type=int)
    a=p.parse_args()
    a.ids=list(map(int,a.devices.split(',')))
    a.out.mkdir(exist_ok=True,parents=True)
    if a.index is not None:worker(a)
    else:
        def slot(j):subprocess.run([sys.executable,'-u',*sys.argv,'--index',str(j)],check=True)
        with ThreadPoolExecutor(len(a.ids))as pool:list(pool.map(slot,range(len(a.ids))))
        validate(a)
