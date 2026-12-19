"""Tight restarts at both fillings for every material with all four warm seeds."""
from solve import Path,np,json,sys,subprocess,ThreadPoolExecutor,os,save,argparse,BASE,label
import restart
from queue import Queue,Empty

def design(source):
    with np.load(source/'distances.npz',allow_pickle=False)as z:
        coords=z['labels'];scores=z['primary']
    assert coords.shape==(86,3)
    keys={}
    for i,c in enumerate(coords):
        v=scores[i,0,[20,28]]
        if not np.isfinite(v).all():continue
        point=tuple(map(int,c))
        keys[point]=dict(point=list(point),old=v.tolist(),cases=['P'])
    for group in sorted(set(k[1:]for k in keys)):
        t=min([k for k in keys if k[1:]==group],key=lambda k:(abs(k[0]-105),k[0]))
        keys[t]['cases'].append('Q')
    return list(keys.values())

def setting(a):
    spec=json.loads((a.out/'design.json').read_text())[a.row]
    restart.PILOT=tuple(spec['point'])
    restart.CASES={k:(6,.12) for k in spec['cases']}
    restart.JUMPS=(28,20)
    a.out=a.out/label(restart.PILOT,BASE,'U')[:-3]
    a.out.mkdir(exist_ok=True,parents=True)
    a.ids=[a.device];a.index=0;a.finer=True
    return spec

def cpu(a):
    spec=setting(a)
    if (a.out/'evidence.json').exists():return
    restart.base(a)
    import dmft_ipt,thf,lattice
    from thermal_analysis import normalized,tv
    lat={};records={};profiles={};native={}
    for c,x,d in restart.tasks():
        t=restart.tag(c,x,d)
        item=json.loads((a.out/(t+'.json')).read_text())
        assert item['filling']==x/10 and item['initial']==d
        records[t]=item;item['valid']=False
        if not item['converged']:continue
        with np.load(a.out/(t+'.npz'),allow_pickle=False) as v:
            m=int(v['sample_len'])
            assert m==6 and np.isclose(v['eta'],.25)
            dw=restart.FINE[c][1]
            assert np.allclose(np.diff(v['w']),dw)
            if c not in lat:
                k,r=thf.sample_BZ_direct(m)
                lat[c]=lattice.Lattice(k,r,thf.SBhamiltonian(),v['w'],float(v['beta']),float(v['gamma_c']))
            dm=v['dm'];sig=v['sig'];mu=float(v['mu']);nf=float(v['nf'])
            H=thf.mean_field_terms({'up':dm,'down':dm},'up')
            u=lat[c].green_sum(mu,sig,H,nf,full_c=True)
            item['cpu_error']=max(float(np.max(abs(u[k]-v[k]))) for k in ('Gf','Gloc','nu'))
            assert item['cpu_error']<5.e-9 and item['dsig']<restart.TS and item['ddm']<restart.TD
            new=u['dm'].copy();new[8:,8:]=u['nf']*np.eye(4)
            try:
                s,_=dmft_ipt._ipt_consistent(u['Gf'],sig,mu,nf,u['nf'],v['w'],float(v['beta']),float(v['eta']),float(v['eta_s']))
            except (ValueError,RuntimeError,ArithmeticError) as e:
                item.update(residual_failure=type(e).__name__)
            else:
                ds=float(np.max(abs(s-sig))/max(np.max(abs(s)),1.e-9))
                dd=float(np.max(abs(new-dm)))
                item.update(next_dsig=ds,next_ddm=dd,valid=bool(ds<restart.TS and dd<restart.TD and item['filling_error']<2.e-6))
            y=-v['Gloc'].imag.sum(1)/np.pi
            step=int(round(.25/dw))
            profiles[t]=normalized(y[::step],v['w'][::step])
            native[t]=normalized(y,v['w'])
    pairs={}
    for c in restart.CASES:
        for x in restart.JUMPS:
            t,b=restart.tag(c,x,'U'),restart.tag(c,x,'D')
            u,r=records[t],records[b]
            pair=dict(valid=u['valid'] and r['valid'])
            if u['converged'] and r['converged']:
                pair.update(tv=float(tv(profiles[t],profiles[b])),native=float(tv(native[t],native[b])),
                    dmu=abs(u['mu']-r['mu']),dnf=abs(u['nf']-r['nf']))
            pairs[f'{c}_{x}']=pair
    save(a.out/'evidence.json',dict(**spec,records=records,pairs=pairs))

def driver(a):
    a.out.mkdir(exist_ok=True,parents=True)
    f=a.out/'design.json'
    plan=design(a.source)
    if f.exists():assert plan==json.loads(f.read_text())
    else:save(f,plan)
    print('Materials',len(plan),'controls',sum('Q'in r['cases'] for r in plan),flush=True)
    jobs=Queue()
    for i,p in sorted(enumerate(plan),key=lambda q:-len(q[1]['cases'])):
        if not (a.out/label(p['point'],BASE,'U')[:-3]/'evidence.json').exists():jobs.put(i)
    def slot(card):
        while True:
            try:row=jobs.get_nowait()
            except Empty:return
            for stage in ['gpu','cpu']:
                subprocess.run([sys.executable,'-u',*sys.argv,'--row',str(row),'--device',str(card),'--step',stage],check=True)
            print('validated',row,plan[row]['point'],flush=True)
    cards=list(map(int,a.devices.split(',')))
    assert len(cards)>0 and len(set(cards))==len(cards)
    with ThreadPoolExecutor(len(cards)) as pool:list(pool.map(slot,cards))
    out=[json.loads((a.out/label(p['point'],BASE,'U')[:-3]/'evidence.json').read_text()) for p in plan]
    assert [r['point'] for r in out]==[r['point'] for r in plan]
    save(a.out/'trials.json',out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('solver','source','grid','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--step',choices=['gpu','cpu'])
    p.add_argument('--row',type=int)
    p.add_argument('--device',type=int)
    a=p.parse_args()
    if a.step=='gpu':
        setting(a)
        restart.launch(a)
    elif a.step=='cpu':cpu(a)
    else:driver(a)
