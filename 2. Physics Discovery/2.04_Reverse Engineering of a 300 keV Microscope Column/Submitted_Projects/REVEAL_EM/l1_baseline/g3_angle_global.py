"""G3 angle-informed global search, exact independent public ray tracing.
Reads only existing development image features and public nominal metadata.
No oracle imports, no truth, no acquisitions.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, least_squares
from g3_lens_map import Model, LENSES, PARAMS, angle_diff

SIG_LOG_M = .015
SIG_ANGLE = .25
STEP = .003

def residual(model, q, rows, mapping):
    r = []
    for row in rows:
        m, a = model.predict(q, row, mapping)
        r.extend([np.log(m / row['magnification']) / SIG_LOG_M,
                  angle_diff(a, row['rotation_mod90_deg']) / SIG_ANGLE])
    return np.asarray(r)

def metrics(model, q, rows, mapping):
    items = []
    for row in rows:
        m, a = model.predict(q, row, mapping)
        items.append(dict(lens=row['lens'], excitation=row['excitation'],
            measured_M=row['magnification'], predicted_M=m,
            relative_error=m / row['magnification'] - 1,
            measured_angle=row['rotation_mod90_deg'], predicted_angle=a,
            angle_error_deg=angle_diff(a, row['rotation_mod90_deg'])))
    return dict(M_RMSE=float(np.sqrt(np.mean([r['relative_error']**2 for r in items]))),
                angle_RMSE=float(np.sqrt(np.mean([r['angle_error_deg']**2 for r in items]))),
                observations=items)

def slope_ratios(model, train, mapping):
    base = next(r for r in train if r['lens'] is None)
    _, nominal_angle = model.predict(np.zeros(12), base, mapping)
    ratios = []
    for name in LENSES:
        rows = [r for r in train if r['lens'] == name]
        dx = np.array([r['excitation'] - 1 for r in rows])
        obs = np.array([angle_diff(r['rotation_mod90_deg'], base['rotation_mod90_deg']) for r in rows])
        pred = np.array([angle_diff(model.predict(np.zeros(12), r, mapping)[1], nominal_angle) for r in rows])
        s_obs = float(dx @ obs / (dx @ dx))
        s_nom = float(dx @ pred / (dx @ dx))
        assert abs(s_nom) > 1e-8
        ratios.append(s_obs / s_nom)
        print(name, 'observed_slope', s_obs, 'nominal_slope', s_nom,
              'approx_gain_width_ratio', ratios[-1], flush=True)
    return np.array(ratios)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('--mapping', choices=['fixed','correlated'], default='correlated')
    ap.add_argument('--generations', type=int, default=35)
    ap.add_argument('--population', type=int, default=8)
    ap.add_argument('--refine', type=int, default=4)
    ap.add_argument('--max-nfev', type=int, default=80)
    args = ap.parse_args()
    nom = json.loads((args.run/'public_nominal.json').read_text(encoding='utf-8'))
    rows = [json.loads(l) for l in (args.run/'features.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    keep = [r for r in rows if r.get('peak_to_median_power',0)>=1000 and r.get('crop_fraction',0)>=.99 and 0<r.get('magnification',0)<=256*28e-6/(4*463e-9)]
    train = [r for r in keep if abs(r['excitation']-.97)>1e-8]
    hold = [r for r in keep if abs(r['excitation']-.97)<=1e-8]
    assert len(hold)>0 and any(r['lens'] is None for r in train) and all(sum(r['lens']==n for r in train)>=2 for n in LENSES), 'insufficient valid grating features'
    model = Model(nom)
    mapping = args.mapping
    out = Path.home()/'REVEAL-EM-results'/datetime.now().strftime('G3_global_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    print('SAVING:', out, flush=True)
    t = time.perf_counter()
    ratios = slope_ratios(model, train, mapping)
    # For a truncated Glaser profile at fixed energy, integrated field is
    # proportional to peak-field * width, if the full field is traversed.
    # Use observed rotation slopes as an approximate initialization ONLY.
    # Geometry stays nominal during global search, and all parameters are
    # subsequently freed for the exact joint fit.
    bounds = [(max(.875, p/1.375), min(1.125, p/.625)) for p in ratios]
    if any(a >= b for a,b in bounds):
        raise ValueError('Rotation-slope initialization inconsistent with allowed bounds')
    def from_gains(g):
        q = np.zeros((4,3))
        q[:,0] = (g-1)/.05
        q[:,1] = (ratios/g-1)/.15
        return q.ravel()
    def objective(q):
        return np.r_[residual(model,q,train,mapping),q]
    def cost(q):
        try:
            r = objective(q)
            if not np.isfinite(r).all(): return 1e30
            return float(.5*(r@r))
        except (ValueError, FloatingPointError):
            return 1e30
    generation=0
    def callback(g, convergence):
        nonlocal generation
        generation += 1
        if generation % 5 == 0 or generation == 1:
            print('GLOBAL generation',generation,'best_training_cost',cost(from_gains(g)),
                  'elapsed_s',round(time.perf_counter()-t,1),flush=True)
        return False
    report = dict(mapping=mapping, seed=int(__import__('os').environ['REVEAL_SEED']), new_acquisitions=0, fit_settings=len(train),
        development_holdout_settings=len(hold), approximate_rotation_product_ratios=ratios.tolist(),
        global_gain_bounds=bounds, nominal_holdout=metrics(model,np.zeros(12),hold,mapping),
        refined=[], limitations='Slope ratios only initialize search; position fixed only in global stage. Existing development holdout is not independent. Noise floors uncalibrated.')
    def save():
        (out/'global_fit.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    save()
    de = differential_evolution(lambda g:cost(from_gains(g)), bounds,
        seed=20261216, maxiter=args.generations, popsize=args.population,
        polish=False, callback=callback, tol=1e-4, updating='immediate', workers=1)
    print('GLOBAL FINISHED',float(de.fun),'evaluations',de.nfev,flush=True)
    report['global'] = dict(cost=float(de.fun), nfev=int(de.nfev), termination=str(de.message),
                           q=from_gains(de.x).tolist())
    save()
    # Preserve several distinct global candidates; choose only by training cost.
    initial = [from_gains(de.x)]
    for i in np.argsort(de.population_energies):
        q = from_gains(de.population[i])
        if all(np.linalg.norm(q-other)>.1 for other in initial):
            initial.append(q)
        if len(initial)>=args.refine: break
    # Include the angle-informed center even if DE population collapsed.
    center = from_gains(np.array([(a+b)/2 for a,b in bounds]))
    if all(np.linalg.norm(center-q)>.1 for q in initial): initial.append(center)
    def jac(q):
        base = objective(q)
        J = np.empty((len(base),12))
        for i in range(12):
            qq=q.copy()
            # Respect bound when approximating derivatives.
            step=STEP if q[i]+STEP<=2.5 else -STEP
            qq[i]+=step
            J[:,i]=(objective(qq)-base)/step
        return J
    for i,q in enumerate(initial):
        q=np.clip(q,-2.5+1e-9,2.5-1e-9)
        fit=least_squares(objective,q,jac=jac,bounds=(-2.5,2.5),
            max_nfev=args.max_nfev,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        theta=model.mu+model.sd*fit.x
        item=dict(start=i,success=bool(fit.success),termination=str(fit.message),cost=float(fit.cost),
            q=fit.x.tolist(),boundary_parameters=[f'{LENSES[j//3]}.{PARAMS[j%3]}' for j,v in enumerate(fit.x) if abs(v)>2.49],
            train=metrics(model,fit.x,train,mapping),holdout=metrics(model,fit.x,hold,mapping),
            data_singular_values=np.linalg.svd(fit.jac[:2*len(train)],compute_uv=False).tolist(),
            estimates={n:{p:float(theta[3*k+j]) for j,p in enumerate(PARAMS)} for k,n in enumerate(LENSES)})
        report['refined'].append(item); save()
        print('REFINED',i,'cost',item['cost'],'holdout_M_RMSE',item['holdout']['M_RMSE'],
              'holdout_angle_RMSE',item['holdout']['angle_RMSE'],'boundary',item['boundary_parameters'],flush=True)
    best=min(report['refined'],key=lambda r:r['cost'])
    report['selected_by_training_cost']=best
    report['seconds']=time.perf_counter()-t
    save()
    print(json.dumps(dict(selected=best,nominal_holdout=report['nominal_holdout'],seconds=report['seconds']),indent=2),flush=True)
    print('SAVED:',out/'global_fit.json',flush=True)

if __name__=='__main__':
    main()
