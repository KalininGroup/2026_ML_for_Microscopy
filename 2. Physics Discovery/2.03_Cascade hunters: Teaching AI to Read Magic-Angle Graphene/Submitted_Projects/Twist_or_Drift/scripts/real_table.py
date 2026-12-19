"""Refit the four sealed primary estimates with the actual nuisance and bootstrap code.

Use only whitelisted experimental metadata. Save the historical uncertainty and
the sensitivity to corrected CT-QMC order side by side. No member of the
submission or experimental comparison table is read by this estimator.
"""
from pathlib import Path
import numpy as np
import sys,argparse,csv,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from chreal.panels import PANELS,load_panel
from chreal.library import Library
from chreal.realfit import fit_panel


def sigma(fit,s):
    floor=np.asarray(s['loco']['mean_est']['rms'])
    mismatch=s['solver_shift_qmc_minus_matched_ipt'][1]
    return np.sqrt(np.asarray(fit['sd_boot'])**2+floor**2+np.array([0.,mismatch**2,0.]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--devices',default='cpu')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--calibration',type=Path,default=ROOT/'results/real')
    a=parser.parse_args()
    devices=None if a.devices=='cpu' else tuple(map(int,a.devices.split(',')))
    lib=Library()
    rows={'synth':[],'synth_qmcfix':[]}
    details={}
    a.out.mkdir(exist_ok=True,parents=True)
    for ds,pn in PANELS:
        panel=load_panel(ds,pn)
        r=fit_panel(lib,panel,devices=devices)
        name=panel['key']
        rec=dict(mean=r['mean'],sd_boot=r['sd_boot'],misfit=r['best_misfit'],best=lib.names[r['best_index']])
        for version in rows:
            path=a.calibration/version/(ds+'_'+pn+'_summary.json')
            with path.open() as f:s=json.load(f)
            sd=sigma(r,s)
            rec[version]=sd.tolist()
            values=[*r['mean'],*sd]
            assert len(values)==6 and np.isfinite(values).all()
            rows[version].append([ds,pn]+[f'{v:.4f}' for v in values])
        details[name]=rec
        print(name,rows['synth'][-1][2:],'fit in',round(r['timing']['wall_s'],2),'seconds',flush=True)
    for key,name in [('synth','real_predictions.csv'),('synth_qmcfix','sensitivity_sorted_qmc.csv')]:
        with (a.out/name).open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow('dataset panel theta eps w0w1 theta_sigma eps_sigma w0w1_sigma'.split())
            w.writerows(rows[key])
    (a.out/'real_reproduction.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
