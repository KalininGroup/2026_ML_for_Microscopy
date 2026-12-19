"""Task 1: common-grid feature checks at the blind CNN fits, plus a QMC reference.

Nuisance optimization holds all three physical parameters fixed. Changes in its
correlation are in-sample descriptive diagnostics, never fit confidence measures.
"""
import csv
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'task2'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.signal import find_peaks
import cascade_hunters as ch
from cascade_hunters.io import gate_to_nu
from cascade_hunters.features import ridge, pinned, windows, resets
from template_match import build_bank, sample, unit_vector, BOUNDS, PARAMETERS

OUT = ROOT/'submission/results/features'


def features(energy, nu, image):
    r = ridge(image, energy, smooth=1., emax=40.)
    mask = pinned(image, energy, tol=4., emax=40.)
    peaks = []
    sm = gaussian_filter1d(image, 1./np.median(np.diff(energy)), axis=0)
    for j in range(len(nu)):
        indices, _ = find_peaks(sm[:,j], prominence=.1*np.ptp(sm[:,j]))
        peaks.extend((float(nu[j]),float(energy[i])) for i in indices)
    return dict(ridge_meV=r.tolist(), pinned_windows=windows(mask,nu),
                pinned_fraction=float(mask.mean()),
                reset_fillings=resets(image,energy,nu,jump=8.,emax=40.),
                edge_ridge_fraction=float(np.mean((r<=energy[0]+1.) | (r>=energy[-1]-1.))),
                peak_candidates_nu_meV=peaks,
                pinned_fraction_by_tolerance={str(t):float(np.mean(np.abs(r)<=t)) for t in [2,4,6]})


def draw(ax, energy, nu, image, feature, title):
    image = image/(np.clip(image,0,None).mean(0,keepdims=True)+1e-12)
    lo, hi = np.percentile(image,[1,99])
    ax.pcolormesh(nu,energy,image,shading='auto',cmap='magma',vmin=lo,vmax=hi,rasterized=True)
    ax.plot(nu,feature['ridge_meV'],color='#55dfe8',lw=1)
    points = np.array(feature['peak_candidates_nu_meV'])
    if len(points):
        ax.scatter(points[:,0],points[:,1],s=3,c='white',alpha=.5)
    for start,end in feature['pinned_windows']:
        ax.axvspan(start,end,color='#4eed83',alpha=.12)
    for value in feature['reset_fillings']:
        ax.axvline(value,color='white',lw=.5,alpha=.4)
    ax.set(title=title,xlabel='Published nominal filling',ylabel='Bias / energy (mV / meV)')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    bank = build_bank()
    rows = list(csv.DictReader((ROOT/'submission/results/real_cnn/predictions.csv').open()))
    summary = []
    all_features = {}
    for row in rows:
        dataset,panel = row['dataset'],row['panel']
        exp = ch.load_experiment(dataset,panel)
        source_nu = gate_to_nu(exp['gate'],exp['panel_meta'])
        energy = np.linspace(max(-40,float(exp['bias'][0])), min(40,float(exp['bias'][-1])),101)
        nu = np.arange(np.ceil(max(-3.5,source_nu[0])*10)/10,
                       np.floor(min(3.5,source_nu[-1])*10)/10+.001,.1)
        ee,nn = np.meshgrid(energy,nu,indexing='ij')
        image = RegularGridInterpolator((exp['bias'],source_nu),exp['didv'])(np.stack([ee,nn],axis=-1))
        image = gaussian_filter1d(np.clip(image,0,None),1.5/(energy[1]-energy[0]),axis=0)
        physical = np.array([float(row[k+'_projected']) for k in ['theta','eps','w0w1']])
        i = next(i for i,r in enumerate(bank[0]) if np.allclose([r[k] for k in ['theta','eps','w0w1']],physical))
        template = bank[3][i]
        nominal = sample(template,bank[1],bank[2],energy,9.5*nu,np.zeros(6))
        x = unit_vector(image)
        objective = lambda p: -float(x @ unit_vector(sample(template,bank[1],bank[2],energy,9.5*nu,p)))
        opt = minimize(objective,np.zeros(6),method='Powell',bounds=BOUNDS,
                       options={'maxfev':300,'xtol':.005,'ftol':.0001})
        params = opt.x if opt.fun < objective(np.zeros(6)) else np.zeros(6)
        adjusted = sample(template,bank[1],bank[2],energy,9.5*nu,params)
        maps = [('Experiment',image),('CNN point: nominal measurement',nominal),
                ('Same physical point: nuisance fit',adjusted)]
        fig,axes = plt.subplots(1,3,figsize=(13,4),layout='constrained')
        prefix = dataset+'_'+panel
        all_features[prefix] = {}
        for ax,(name,img) in zip(axes,maps):
            f = features(energy,nu,img)
            all_features[prefix][name] = f
            draw(ax,energy,nu,img,f,name)
        nominal_corr = -objective(np.zeros(6))
        fitted_corr = -objective(params)
        fig.suptitle(f'{dataset}/{panel}: {bank[0][i]["name"]}\n'
                     f'Fixed physical parameters; Pearson {nominal_corr:.3f} to {fitted_corr:.3f}; '
                     'cyan: strongest peak, white dots: untracked peaks',fontsize=10)
        fig.savefig(OUT/(prefix+'.png'),dpi=150)
        plt.close(fig)
        f = all_features[prefix]['Experiment']
        summary.append(dict(dataset=dataset,panel=panel,cascade=bank[0][i]['name'],
            nominal_correlation=nominal_corr,nuisance_correlation=fitted_corr,
            pinned_fraction=f['pinned_fraction'],edge_ridge_fraction=f['edge_ridge_fraction'],
            reset_candidates=len(f['reset_fillings']),energy_min=float(energy[0]),energy_max=float(energy[-1]),
            filling_min=float(nu[0]),filling_max=float(nu[-1]),
            **dict(zip(PARAMETERS,map(float,params))),
            near_bound=','.join(k for k,v,(lo,hi) in zip(PARAMETERS,params,BOUNDS) if min(v-lo,hi-v)<.03*(hi-lo))))
    with (OUT/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
    (OUT/'features.json').write_text(json.dumps(all_features,indent=2),encoding='utf-8')
    # QMC #2: local THF symmetric phase, 11.6 K, matching the IPT grid
    # temperature. Full physical parameters and spectral projections differ
    # or are unspecified; no parameter-matched solver-bias claim follows.
    dat=np.loadtxt(ch.io.data_dir()/'theory/qmc/cascade_plot_2/aw_tot.dat')
    occupations,n_indices=np.unique(dat[:,0],return_inverse=True)
    source_nu=occupations-12
    qenergy,e_indices=np.unique(dat[:,1],return_inverse=True)
    assert len(source_nu)*len(qenergy)==len(dat)
    assert len(np.unique(e_indices*len(source_nu)+n_indices))==len(dat)
    qimage=np.empty((len(qenergy),len(source_nu)))
    qimage[e_indices,n_indices]=dat[:,2]
    energy=np.arange(-40.,40.001,.8)
    nu=np.arange(-3.5,3.501,.1)
    ee,nn=np.meshgrid(energy,nu,indexing='ij')
    qi=RegularGridInterpolator((qenergy,source_nu),qimage)(np.stack([ee,nn],axis=-1))
    # Representative IPT point, explicitly not a known ground-truth pairing.
    i=next(i for i,r in enumerate(bank[0]) if r['name']=='th1.06_xi10_eps6')
    ipt=sample(bank[3][i],bank[1],bank[2],energy,9.5*nu,np.zeros(6))
    qi=gaussian_filter1d(qi,1.5/.8,axis=0)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    result={}
    for ax,name,img in zip(axes,['QMC #2: local THF, 11.6 K','Representative IPT: Af + 0.15 Ac, grid T'],[qi,ipt]):
        f=features(energy,nu,img);result[name]=f;draw(ax,energy,nu,img,f,name)
    fig.suptitle('Both 11.6 K; physical-parameter pairing and orbital projection are not matched',fontsize=10)
    fig.savefig(OUT/'qmc_ipt_reference.png',dpi=150);plt.close(fig)
    result['limitations']='Both 11.6 K. QMC total local spectrum versus IPT Af+c admixture; full physical-parameter correspondence unavailable. No quantitative IPT correction inferred.'
    result['ipt_temperature_K']=float(ch.load_theory('th1.06_xi10_eps6').meta['T'])
    (OUT/'qmc_features.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Wrote seven real-panel comparisons and QMC reference to',OUT)


if __name__=='__main__':
    main()
