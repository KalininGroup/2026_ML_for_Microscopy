"""Common-support comparisons of matched continua with no author-angle inputs."""
from solve import (sys,ROOT,keys,Path,BASE,CONTROL,PILOT,label,save,np,json,argparse,csv)
from summarize import KEYS,analyze
from scipy.interpolate import interp1d
from thermal_analysis import (normalized,tv,table,thermal_folder,material,Library,eligibility,
                         decision,select_panel,load_panel,PANELS)
def read(folder):
    fail=folder/'no_convergence.json'
    if fail.is_file():return {},json.loads(fail.read_text())
    d=json.loads((folder/'finished.json').read_text())
    q=json.loads((folder/'cpu_check.json').read_text())
    assert q['states']==d['retained'] and q['max_cpu_difference']<5.e-9
    with (folder/'convergence.csv').open() as f:data=list(csv.DictReader(f))
    assert len(data)==41
    with np.load(folder/'spectrum.npz',allow_pickle=False) as t:
        j=np.rint(t['nu']*10).astype(int)
        assert np.all(np.diff(j)>0) and len(j)==d['retained']
        valid={};excess=[]
        for i,k in enumerate(j):
            m=data[k]
            assert m['converged']=='True' and abs(float(m['nu'])-k/10.)<1.e-6
            if abs(float(m['solver_nu'])-k/10.)>=.0002:
                excess.append(k/10.);continue
            valid[int(k)]={'Af':t['Af'][i],'Ac':t['Ac'][i],'nf':float(m['nf']),
                     'mu':float(m['mu_meV']),'w':t['w']}
    assert np.allclose(excess,q['excess_filling_error'])
    d['filling_outliers']=excess
    return valid,d

def common(source,n=35):
    return sorted(set.intersection(*(set(i) for i in source))&set(range(n+1)))
def projected(trajs,rows,w,tag='primary'):
    if not rows:return None
    scale={'primary':1.5,'f_only':1.5,'raw':0.,'blur3':3.}[tag]
    def data(tr,k):
        v=tr[k]
        return np.interp(w,v['w'],v['Af'] if tag=='f_only' else v['Af']+v['Ac'])
    z=np.array([[data(tr,k) for k in rows] for tr in trajs])
    return normalized(z,w,scale,40.)
def bundle(a,v,names):
    A={};meta={}
    for h in names:
        if h=='U0':folder=thermal_folder(a.thermal,v,11.6)
        else:folder=a.grid/label(v,BASE if h[-1]=='A' else CONTROL,h[0])
        A[h],meta[h]=read(folder)
        m=meta[h]
        assert [round(m['theta']*100),round(m['eps']),round(m['w0w1']*10)]==list(v)
        assert m['T']==11.6
    return list(A.values()),meta
def pilot(a):
    w=Library(names=[]).w
    t,m=bundle(a,PILOT,['UA','DA'])
    ix=common(t)
    z=projected(t,ix,w)
    assert len(ix)>0 and np.abs(z.sum(-1)-1.).max()<1.e-10
    q=tv(z[0],z[1])
    print('reference code check',len(ix),q.mean(),q.max(),np.array(ix)[q.argmax()])
    save(a.out/'pilot.json',dict(trajectory=m,ix=ix,divergence=q.tolist()))

def auxiliary(a,w):
    anchors=[PILOT]+[(t,6,8) for t in (100,102,104,106,108,110)]
    ct=np.full((7,4,36),np.nan);qm=np.full((4,36),np.nan)
    control_info=[]
    for i,v in enumerate(anchors):
        traj,meta=bundle(a,v,['UA','DA','UB','DB'])
        support=common(traj)
        control_info.append(dict(v=list(v),status=meta,rows=support))
        if not support:continue
        z=projected(traj,support,w)
        for j,(u,d) in enumerate([(0,1),(2,3),(0,2),(1,3)]):ct[i,j,support]=tv(z[u],z[d])
        if i==0:
            occ,Y,_=table('cascade_plot_2','aw_tot.dat',w)
            q=normalized(interp1d(occ-12.,Y,axis=0,bounds_error=True)(np.array(support)/10.),w)
            for k in range(4):qm[k,support]=tv(z[k],q)
    save(a.out/'anchors.json',control_info)
    return dict(control=ct,qmc=qm,anchor_labels=anchors)

def measure(a):
    materials=keys()
    arms=['DA','UA','U0']
    lib=Library(names=[])
    w=lib.w
    values={k:np.full((len(materials),2,36),np.nan) for k in [*KEYS,'nf','mu']}
    catalog={m:{k:[] for k in arms} for m in ['eligible','strict']}
    status=[]
    for i,v in enumerate(materials):
        traj,sts=bundle(a,v,arms)
        ix=common(traj);full=common(traj,40)
        record=dict(point=list(v),states=sts,used=ix,matched=full,eligible=False,strict=False)
        status.append(record)
        if ix:
            for tag in KEYS:
                z=projected(traj,ix,w,tag)
                values[tag][i,0,ix]=tv(z[0],z[1])
                values[tag][i,1,ix]=tv(z[2],z[1])
            for tag in ('mu','nf'):
                vals=np.array([[x[k][tag] for k in ix] for x in traj])
                values[tag][i,0,ix]=vals[0]-vals[1]
                values[tag][i,1,ix]=vals[2]-vals[1]
        if len(full)<34 or 0 not in full or max(full)<35:continue
        for arm,tr in zip(arms,traj):
            start=len(lib.items)
            label_name='direction_'+arm+'_%03d_%02d_%d'%v
            assert np.all(np.diff(full)>0)
            lib.add(label_name,np.array(full)/10.,tr[0]['w'],np.array([tr[j]['Af'] for j in full]),
                 np.array([tr[j]['Ac'] for j in full]),kind='direction',theta=v[0]/100.,eps=v[1],w0w1=v[2]/10.)
            it=lib.items[start]
            assert material(it)==v
            check=eligibility(it)
            record.update(check)
            for mode in catalog:
                if check[mode]:catalog[mode][arm].append(it['name'])
    save(a.out/'materials.json',dict(status=status,catalog=catalog))
    np.savez_compressed(a.out/'distances.npz',**values,**auxiliary(a,w),labels=np.array(materials))
    analyze(a.out,False)
    predictions={}
    names=set(sum(catalog['eligible'].values(),[]))
    lib.items=[i for i in lib.items if i['name'] in names]
    libmap={i['name']:i for i in lib.items}
    assert len(names)==len(libmap)
    tables={}
    if names:
        devices=list(map(int,a.devices.split(',')))
        cache=a.out/'cache';cache.mkdir(exist_ok=True)
        for pair in PANELS:
            p=load_panel(*pair)
            tables[p['key']]=select_panel(lib,p,cache,devices,'64')
        groups={k:{k:r} for k,r in tables.items()}
        for name in ('wong2020','oh2021'):
            groups[name]={k:v for k,v in tables.items() if k.startswith(name+'/')}
            assert len(groups[name])==2
        for tag,group in catalog.items():
            n=len(group['UA'])
            assert all([material(libmap[n]) for n in group[arm]]==[material(libmap[n]) for n in group['UA']] for arm in arms)
            choices=predictions[tag]=dict(n=n,scans={})
            if not n:continue
            for k,t in groups.items():
                res=choices['scans'][k]={arm:decision(names,t,libmap) for arm,names in group.items()}
                if '/' not in k:print('device',tag,n,k,[(x,round(z['heldout'],6),z['all']['theta']) for x,z in res.items()],flush=True)
    save(a.out/'measured.json',predictions)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--thermal',type=Path,required=True)
    p.add_argument('--grid',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    (pilot if a.pilot else measure)(a)
