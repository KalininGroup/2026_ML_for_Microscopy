"""Tight same-filling restarts at a predeclared grid of controls."""
from solve import ROOT,Path,subprocess,sys,ThreadPoolExecutor,os,np,json,label,BASE,PILOT,save,argparse
from scipy.interpolate import interp1d
JUMPS=(28,20,18,27,29)
CASES={'base':(6,.12),'low':(6,.06),'high':(6,.20),'dense':(12,.12)}
FINE={'P':(6,.125,.25),'Q':(6,.0625,.25),'R':(12,.125,.25),'S':(6,.125,.125)}
N=600
TS,TD=.0005,.00005
def base(a):
    path=a.grid/label(PILOT,BASE,'U')/'params.json'
    os.environ.update(IPT_TERMS='lmf',IPT_PARAMS=str(path.resolve()),IPT_NPROC='1',IPT_BACKEND='numba')
    for key in ('IPT_U','IPT_U2','IPT_T0'):os.environ.pop(key,None)
    sys.path.insert(0,str(a.solver.resolve()/'src'))
def tag(c,x,d):return f'{c}_{x:02d}_{d}'
def launch(a):
    base(a)
    import cupy as cp
    cp.cuda.Device(a.ids[a.index]).use()
    cp.get_default_memory_pool().set_limit(size=768*2**20)
    import lmf_gpu
    lmf_gpu.enable()
    import dmft_ipt
    old=dmft_ipt.find_mu
    def fn(*args,**kw):
        kw['tol']=1.e-6
        return old(*args,**kw)
    dmft_ipt.find_mu=fn
    for i,(c,x,d) in enumerate(tasks()):
        if i%len(a.ids)!=a.index:continue
        output=a.out/tag(c,x,d)
        if output.with_suffix('.json').exists():continue
        n,mix=CASES[c]
        p=a.grid/label(PILOT,BASE,d)/'states'/f'nu_{x/10:+.2f}.npz'
        with np.load(p,allow_pickle=False) as t:
            assert bool(t['converged']) and abs(float(t['nu'])-x/10)<.0002
            if a.finer:
                from ipt import grid
                _,dw,eta=FINE[c]
                wf=grid(300.,dw)
                sf=np.interp(wf,t['w'],t['sig'])
                stride=round(.25/dw)
                assert np.array_equal(wf[::stride],t['w']) and np.array_equal(sf[::stride],t['sig'])
                p=a.out/('init_'+tag(c,x,d)+'.npz')
                np.savez(p,w=wf,sig=sf,dm=t['dm'],mu=t['mu'])
            else:dw=eta=.25
        item=dict(condition=c,sample_len=n,mix=mix,filling=x/10.,initial=d)
        if a.finer:item.update(dw=dw,eta=eta)
        try:
            r=dmft_ipt.solve(x/10.,11.6,n,seed=str(p),maxit=N,mix=mix,tol_sig=TS,tol_dm=TD,
                             dw=dw,eta=eta,verbose=False)
        except (ValueError,RuntimeError,ArithmeticError) as e:
            item.update(converged=False,exception=type(e).__name__,reason=str(e)[:135])
        else:
            assert np.isfinite(r['hist']).all() and np.isfinite(r['Gloc']).all()
            item.update(converged=bool(r['converged']),dsig=float(r['hist'][-1][7]),ddm=float(r['hist'][-1][8]),
                        nf=float(r['nf']),mu=float(r['mu']),iterations=len(r['hist']),filling_error=abs(float(r['nu'])-x/10))
            np.savez_compressed(output.with_suffix('.npz'),**r)
        save(output.with_suffix('.json'),item)
        print(output.name,item['converged'],item.get('iterations'),item.get('filling_error'),flush=True)
def tasks():return [(c,x,d) for c in CASES for x in JUMPS for d in ('U','D')]
def cpu(a):
    base(a)
    import dmft_ipt,thf,lattice
    from thermal_analysis import table,normalized,tv,Library
    w=Library(names=[]).w
    occ,Y,_=table('cascade_plot_2','aw_tot.dat',w)
    qmc=interp1d(occ-12.,Y,axis=0,bounds_error=True)
    records={};profiles={};lat={};fine={}
    for c,x,d in tasks():
        t=tag(c,x,d)
        data=json.loads((a.out/(t+'.json')).read_text())
        records[t]=data
        data['valid']=False
        if not data['converged']:continue
        with np.load(a.out/(t+'.npz'),allow_pickle=False) as v:
            m=int(v['sample_len'])
            cell=(m,len(v['w']))
            if cell not in lat:
                k,r=thf.sample_BZ_direct(m)
                lat[cell]=lattice.Lattice(k,r,thf.SBhamiltonian(),v['w'],float(v['beta']),float(v['gamma_c']))
            dm=v['dm'];sig=v['sig'];mu=float(v['mu']);nf=float(v['nf'])
            H=thf.mean_field_terms({'up':dm,'down':dm},'up')
            u=lat[cell].green_sum(mu,sig,H,nf,full_c=True)
            data['cpu_error']=max(float(np.max(abs(u[k]-v[k]))) for k in ('Gf','Gloc','nu'))
            assert data['cpu_error']<5.e-9 and data['dsig']<TS and data['ddm']<TD
            data['valid']=bool(data['filling_error']<2.e-6)
            new=u['dm'].copy();new[8:,8:]=u['nf']*np.eye(4)
            try:
                s,_=dmft_ipt._ipt_consistent(u['Gf'],sig,mu,nf,u['nf'],v['w'],float(v['beta']),float(v['eta']),float(v['eta_s']))
            except (ValueError,RuntimeError,ArithmeticError) as e:
                data.update(recheck=False,reason=str(e)[:135])
            else:
                ds=float(np.max(abs(s-sig))/max(np.max(abs(s)),1.e-9))
                dd=float(np.max(abs(new-dm)))
                data.update(next_dsig=ds,next_ddm=dd,recheck=bool(ds<TS and dd<TD and data['valid']))
            A=np.interp(w,v['w'],-v['Gloc'].imag.sum(1)/np.pi)
            profiles[t]=normalized(A,w)
            if a.finer:
                assert np.isclose(data['dw'],np.diff(v['w'])[0]) and np.isclose(data['eta'],v['eta'])
                fine[t]=normalized(-v['Gloc'].imag.sum(1)/np.pi,v['w'])
            data['qmc_tv']=float(tv(profiles[t],normalized(qmc(x/10.),w)))
    pairs=[]
    for c in CASES:
        for x in JUMPS:
            t,b=tag(c,x,'U'),tag(c,x,'D')
            u,r=records[t],records[b]
            pair=dict(setting=c,tick=x,both=bool(u['valid'] and r['valid']))
            if pair['both']:
                pair.update(tv=float(tv(profiles[t],profiles[b])),d_mu=abs(u['mu']-r['mu']),d_nf=abs(u['nf']-r['nf']),
                            both_checked=bool(u['recheck'] and r['recheck']),closer='U' if u['qmc_tv']<r['qmc_tv'] else
                            'D' if u['qmc_tv']>r['qmc_tv'] else 'tie')
                if a.finer:pair['native']=float(tv(fine[t],fine[b]))
            pairs.append(pair)
            print(c,x,round(pair.get('tv',-1),5),pair.get('both_checked'),flush=True)
    primary=[p for p in pairs if p['tick']==28 and p['setting'] in (('P','Q') if a.finer else ('base',))]
    assert len(primary)==(2 if a.finer else 1)
    passed=all(p.get('both_checked',False) and p['tv']>.05 for p in primary)
    save(a.out/'summary.json',dict(primary_persists=passed,records=records,pairs=pairs))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--solver',type=Path,required=True)
    p.add_argument('--grid',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--index',type=int)
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--finer',action='store_true')
    a=p.parse_args()
    if a.finer:CASES={k:(v[0],.12) for k,v in FINE.items()}
    a.ids=list(map(int,a.devices.split(',')))
    a.out.mkdir(exist_ok=True,parents=True)
    if a.index is not None:launch(a)
    else:
        if not a.verify_only:
            def slot(z):
                subprocess.run([sys.executable,'-u',*sys.argv,'--index',str(z)],check=True)
            with ThreadPoolExecutor(len(a.ids)) as pool:list(pool.map(slot,range(len(a.ids))))
        cpu(a)
