"""Published STM discrepancy replay. Fixed, disjoint raw gate columns for fit and check."""
import json,itertools
import numpy as np
from scipy.ndimage import gaussian_filter1d
from matcher import Matcher,shapes,sample,mse_table

from library import check,verify,open_bank,HERE,PARAM
FILES={
    'Wong':('fig1c_low_res.npz',-37.2,38.6,'63e46ae441332f4ced408390e1defa935f54a108ea8165f97fd71e4e392a25ac'),
    'Choi':('choi2021natphys_fig4a.npz',-4.88,5.41,'160706f2dcf60a7113d47d5a0cd6e92dbca5bf1e5db14c67b9b294778ecc9755'),
    'Oh':('oh2021_fig1c.npz',-44.9,52.,'65f2bb9cd499236f7bd065685cc5c61f0fa19280fbbf8edf388313b56dfe1c4d')}
U=np.arange(-24,25)*.12
TRAIN=(abs(U)>1)&(np.arange(len(U))%2==0)
SHIFTS=np.array(list(itertools.product(np.arange(-1.5,1.51,.75),np.arange(-1.5,1.51,.5))))

def observe(y,lo,hi):
    bias,g,M=[y[k].astype(float) for k in ('bias','gate','didv')]
    nu=(g-(lo+hi)/2)*8/(hi-lo)
    c=np.abs(nu[:,None]-U).argmin(0)
    assert len(set(c))==len(U) and np.max(abs(nu[c]-U))<.061
    assert np.all(np.isfinite(M[:,c])) and np.all(np.diff(bias)>0)
    # No interpolation across gates. Each measured column belongs to one partition.
    x=gaussian_filter1d(M[:,c].T,1.1/np.diff(bias).mean(),axis=1)
    return x,bias,nu[c],c

def fit(model,Y,bias,u):
    # All bank, calibration and resolution selection occurs on TRAIN only.
    E=model.e+SHIFTS[:,0,None,None]+SHIFTS[:,1,None,None]*u[None,:,None]
    x=shapes(sample(Y,bias,E),model.e)
    delta=model.q[:,None]-u
    penalty=(.12*delta**2+3*np.maximum(abs(delta)-.32,0)**2).astype('f')
    costs=[]
    for bank in model.bank:
        d=mse_table(x,bank)+penalty[None,:,None,:]
        costs.append(d.min(1).mean(-1))
    costs=np.stack(costs,axis=1)
    j,h,s=np.unravel_index(costs.argmin(),costs.shape)
    raw=((x[s,None]-model.bank[h,j,:,None,:])**2).mean(-1)
    indices=np.argmin(raw+penalty,axis=0)
    np.testing.assert_allclose((raw+penalty).min(0).mean(),costs[j,h,s],atol=2e-6)
    # Estimate a smooth gate map on the fit columns, then lock it.
    X=np.stack([np.ones_like(u),u/3,(u/3)**2],axis=1)
    beta=np.linalg.solve(X.T@X+np.eye(3)*.1,X.T@(model.q[indices]-u))
    order=np.argsort(costs.min((1,2)))[:3]
    return int(j),int(h),int(s),beta,[(model.names[i],float(costs[i].min())) for i in order]

def measure(model,obs):
    x,bias,nu,c=obs
    j,h,s,beta,ranks=fit(model,x[TRAIN],bias,nu[TRAIN])
    v=nu[~TRAIN]
    q=v+np.stack([np.ones_like(v),v/3,(v/3)**2],axis=1)@beta
    idx=np.abs(model.q[:,None]-q).argmin(0)
    offset,drift=SHIFTS[s]
    actual=shapes(sample(x[~TRAIN],bias,model.e+offset+drift*v[:,None]),model.e)
    expected=model.bank[h,j,idx]
    diff=actual-expected
    us=U[~TRAIN]
    masks={'all':us==us,'center':abs(us)<=1,'hole':us< -1,'electron':us>1}
    bands={'all':model.e==model.e,'negative':model.e< -8,'low':abs(model.e)<=8,'positive':model.e>8}
    rms={a+'_'+b:float(np.sqrt(np.mean(diff[m][:,n]**2))) for a,m in masks.items() for b,n in bands.items()}
    return dict(best=model.names[j],top3=ranks,width=model.widths[h],mix=model.mix[h],
                offset=offset,drift=drift,gate_delta=beta.tolist(),rms=rms,
                fit_columns=c[TRAIN].tolist(),check_columns=c[~TRAIN].tolist(),
                check_nu=v.tolist(), mapped_nu=model.q[idx].tolist(),
                observed=actual.tolist(), predicted=expected.tolist(), signed=diff.tolist())


def run(root, experimental, out):
    sources = json.loads(verify(HERE / 'sources.json',
        '1e48e0c79ac7454e378db694c8fb27b3876d7f30f399ba8bc17cff419cf066be').read_text())
    bank = open_bank(root / 'theory/ipt')
    model = Matcher('full', limit=28)
    rows = {}
    for name, (flat, lo, hi, digest) in FILES.items():
        m = sources[name]
        units = m['units']
        cal = m['calibration']
        check(units['gate'] == 'V' and units['bias'] == 'mV' and
              (lo, hi) == (cal['V_g_nu_minus4'], cal['V_g_nu_plus4']), name)
        file = experimental / m['source']
        if not file.exists():
            file = experimental / flat
        with np.load(verify(file, digest), allow_pickle=False) as y:
            for field, info in m['arrays'].items():
                a = y[field]
                check(list(a.shape) == info['shape'] and np.isfinite(a).all() and
                      np.allclose([a.min(), a.max()], [info['min'], info['max']]), field)
            check(np.all(np.diff(y['gate']) > 0), 'Gate orientation')
            obs = observe(y, lo, hi)
        r = measure(model, obs)
        r['parameters'] = {k: bank[r['best']][k] for k in PARAM}
        check(len(set(r['fit_columns'] + r['check_columns'])) == 49, name)
        rows[name] = r
    # Compare only after fitting. These historical outputs are never training inputs.
    history = json.loads(verify(HERE / 'historical.json',
        '646d8df2ed075fe154e2d4d093a43bede82be8543e5ab3615b432e207980d26f').read_text())
    historic = history['rms']
    maxima = {key: max(r[key] for r in historic.values()) for key in ('all_all', 'center_low')}
    result = dict(energy_meV=model.e.tolist(), target_nu=U[~TRAIN].tolist(),
                  historical_n=len(historic), historical_max=maxima, rows=rows)
    (out / 'real.json').write_text(json.dumps(result, allow_nan=False))
    from figures import render
    render(result, out)
