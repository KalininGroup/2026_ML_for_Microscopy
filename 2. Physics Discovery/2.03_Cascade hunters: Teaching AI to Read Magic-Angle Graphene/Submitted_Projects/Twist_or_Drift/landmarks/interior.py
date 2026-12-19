"""Recheck feature locations without treating a boundary as an observed peak."""
from pathlib import Path
import numpy as np
import sys, argparse, itertools, json
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
for root in Path(__file__).resolve().parents[1:3]:
    if (root/'src'/'chreal').exists():sys.path.insert(0,str(root/'src'))
from chreal import features as F
from chreal.panels import load_panel,nominal_nu,PANELS
from chreal.library import Library,load_qmc,load_run_npz


def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    if isinstance(x,np.bool_):return bool(x)
    if isinstance(x,np.integer):return int(x)
    return x


def jump(r,g,end,touched):
    magn=np.abs(np.diff(r)); mid=(g[1:]+g[:-1])/2
    a=[]
    for n in range(-4,5):
        h=np.flatnonzero((abs(mid-n)<=.50000001)&np.isfinite(magn)&(magn>=8.))
        if not len(h):a.append(None);continue
        k=h[np.argmax(magn[h])]
        a.append(dict(integer=n,mid=mid[k],jump=magn[k],energies=r[k:k+2],
                      endpoint=bool(touched[k] or touched[k+1])))
    return a


def original(nu,M,E,kind):
    g,Y=F.to_common_grid(nu,M,mode=kind)
    which=np.abs(E)<=60.+1.e-9
    sel=E[which]
    r=F.ridge(Y,E)
    ref=F.extract(nu,M,E,mode=kind)
    np.testing.assert_allclose(r,ref['ridge'],equal_nan=True)
    records=jump(r,g,sel,(np.isclose(r,sel.min())|np.isclose(r,sel.max())))
    for d,loc,mag in zip(records,ref['reset'],ref['reset_jump']):
        if d is None:assert np.isnan(loc) and np.isnan(mag)
        else:np.testing.assert_allclose([d['mid'],d['jump']],[loc,mag])
    return dict(reset=records,branch=ref['branch'],width=ref['width'],limits=[sel[0],sel[-1]])


def peaks(g,vals,E,emax=60.,smooth=1.5,prom=.05,degree=-1,detail=False):
    include=abs(E)<=emax+1.e-9
    energy=E[include]
    assert len(energy)>=4 and (np.diff(energy)>0).all()
    dx=float(np.median(np.diff(energy)))
    data=F._detrend(vals[:,include],energy,degree)
    data=gaussian_filter1d(data,smooth/dx,axis=1)
    interior=(energy>=energy[0]+2-1.e-9)&(energy<=energy[-1]-2+1.e-9)
    ridge=np.full(len(g),np.nan);shoulder=ridge.copy()
    for i,y in enumerate(data):
        if not np.isfinite(y).all():continue
        spread=np.ptp(y)
        if spread<=0.:continue
        idx=find_peaks(y,prominence=prom*spread)[0]
        idx=idx[interior[idx]]
        if not len(idx):continue
        main=idx[np.argmax(y[idx])]
        # Retain a measured bin for both ridge and side feature.
        ridge[i]=energy[main]
        side=idx[abs(energy[idx])>6.+1.e-9]
        if len(side):shoulder[i]=energy[side[np.argmax(y[side])]]
    lower=[];upper=[];branch=[];visible=[];coverage=[]
    for n in range(-4,4):
        ids=(g>n+1.e-9)&(g<n+1.-1.e-9)
        assert ids.sum()==9
        slab=ids&(abs(g-n-.5)<=.1000001)&np.isfinite(shoulder)
        assert slab.sum()<=3
        recorded=(ids&np.isfinite(ridge)).sum()
        pinned=(ids&(abs(ridge)<=4.+1.e-9)).sum()
        lower.append(.1*pinned);upper.append(.1*(pinned+9-recorded))
        visible.append(slab.sum());coverage.append(recorded)
        branch.append(np.median(shoulder[slab]) if slab.sum()>=2 else np.nan)
    table=dict(lower=np.array(lower),upper=np.array(upper),count=coverage,branch=np.array(branch),side_count=visible,
               reset=jump(ridge,g,energy,np.zeros(len(ridge),bool)))
    if detail:table.update(nu=g,ridge=ridge,shoulder=shoulder)
    return table


def matched(side,measure,ip,qm):
    def theoretical(rec):
        y=rec['branch']; return .5*(y[5:]-y[2::-1]) * side
    z=measure['branch'][5:] if side>0 else measure['branch'][2::-1]
    result=[]
    for k,(o,i,q) in enumerate(zip(z,theoretical(ip),theoretical(qm)),1):
        diff=abs(i-o)-abs(q-o)
        result.append(dict(filling=side*(k+.5),observed=o,ipt=i,qmc=q,
                     ipt_error=abs(i-o),qmc_error=abs(q-o),ipt_loss_minus_qmc=diff))
    return result


def compare(rows):
    obs=[v for lst in rows.values() for v in lst]
    assert len(obs)==6
    use=[v for v in obs if np.isfinite(v['ipt_loss_minus_qmc'])]
    return dict(measured=sum(np.isfinite(v['observed']) for v in obs),comparable=len(use),
                qmc=sum(v['ipt_loss_minus_qmc']>1.e-8 for v in use),
                ipt=sum(v['ipt_loss_minus_qmc']< -1.e-8 for v in use),
                mae_ipt=np.mean([v['ipt_error'] for v in use]) if use else None,
                mae_qmc=np.mean([v['qmc_error'] for v in use]) if use else None)


def run(a):
    s=Library(names=[],wcrop=110.)
    nu,w,f,c=load_run_npz(a.ipt)
    s.add('ipt',nu,w,f,c,'ipt')
    nu,w,z=load_qmc()
    s.add('qmc',nu,w,z,np.zeros_like(z),'qmc',mirrored=True)
    table={};groups={};source={}
    for name,it in zip(('ipt','qmc'),s.items):
        E,M=F.theory_map(it,s.w,0.,0.,total=True)
        source[name]=(it['nu'],M,E,'nearest')
    for ds,pn in PANELS:
        p=load_panel(ds,pn)
        source[p['key']]=(nominal_nu(p),p['didv'].T,p['bias'],'mean')
        if pn in ('fig1c_low_res','fig1c'):
            groups[ds]=p
            for name,it in zip(('ipt','qmc'),s.items):
                E,M=F.theory_map(it,s.w,p['T_K'],p['V_mod'],E=p['bias'],total=True)
                source[ds+'_'+name]=(it['nu'],M,E,'nearest')
    assert len(groups)==2
    control=json.loads(a.features.read_text())
    for name,(v,Y,e,method) in source.items():
        g,Z=F.to_common_grid(v,Y,mode=method)
        table[name]=dict(default=original(v,Y,e,method),interior=peaks(g,Z,e,detail=True))
        if name in control['experiment']:
            ref=control['experiment'][name]['default']
            for field in ('branch','width'):
                target=np.array(ref[field],float)
                np.testing.assert_allclose(table[name]['default'][field],target,equal_nan=True,atol=.00051)
        rr=table[name]['default']['reset'];valid=[v for v in rr if v]
        print(name,len(valid),'jumps including',sum(v['endpoint'] for v in valid),'endpoints',
              len([v for v in table[name]['interior']['reset'] if v]),'interior jumps',flush=True)
    native={}
    for sign in [1,-1]:
        k='plus' if sign==1 else 'minus'
        for method in ('default','interior'):
            detail={ds:matched(sign,table[p['key']][method],table['ipt'][method],table['qmc'][method])
                    for ds,p in groups.items()}
            native[k+'_'+method]=dict(rows=detail,**compare(detail))
            print(k,method,compare(detail),flush=True)
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/'peaks.json').write_text(json.dumps(clean(dict(catalogue=table,native=native)),allow_nan=False,indent=2)+'\n')
    # Cache common binning. An offset changes only the measured gate mapping.
    bins={}
    for n,(v,Y,e,m) in source.items():
        if '/' in n:
            ds,pn=n.split('/')
            if ds not in groups or n!=groups[ds]['key']:continue
            for dv in (0.,-.5,.5):
                bins[n,dv]=(*F.to_common_grid(v-dv/groups[ds]['dV'],Y,mode=m),e)
        else:bins[n,0.]=(*F.to_common_grid(v,Y,mode=m),e)
    rows=[];reset_sensitivity={}
    for emax,smooth,prom,deg in itertools.product([60.,40.],[1.5,1.,2.],[.05,0.,.10],[-1,1]):
        rec={key:peaks(*arr,emax,smooth,prom,deg) for key,arr in bins.items()}
        for name,value in rec.items():
            bucket=reset_sensitivity.setdefault(str(int(emax))+'_'+name[0],[])
            bucket.append([np.nan if v is None else v['mid'] for v in value['reset']])
        for dv in [0.,-.5,.5]:
            for sign in [1,-1]:
                detail={ds:matched(sign,rec[p['key'],dv],rec[ds+'_ipt',0.],rec[ds+'_qmc',0.]) for ds,p in groups.items()}
                out=dict(limit=emax,sigma=smooth,prom=prom,detrend=deg,delta_V=dv,side=sign,
                         **compare(detail))
                if (smooth,prom,deg,dv)==(1.5,.05,-1,0.):out['observations']=detail
                rows.append(out)
    assert len(rows)==216
    freq={}
    for k,lst in reset_sensitivity.items():
        A=np.array(lst)
        freq[k]=dict(tests=len(A),by_integer=[])
        for col in A.T:
            vals=col[np.isfinite(col)]
            freq[k]['by_integer'].append(dict(n=len(vals),quantiles=np.quantile(vals,[0.,.5,1.]) if len(vals) else None))
    (a.out/'sensitivity.json').write_text(json.dumps(clean(dict(matched=rows,reset=freq)),indent=2,allow_nan=False)+'\n')
    for sign in [1,-1]:
        for e in [60.,40.]:
            sub=[r for r in rows if r['side']==sign and r['limit']==e]
            print(sign,e,'n=54, all comparable',sum(r['comparable']==6 for r in sub),
                  'qmc lower',sum(r['mae_qmc']<r['mae_ipt'] for r in sub if r['comparable']),
                  'without any',sum(r['comparable']==0 for r in sub),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('ipt','features','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
