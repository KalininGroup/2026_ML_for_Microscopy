"""Independent, approximate forward-template search on two broad real STM panels.

No CNN candidate or measured twist angle enters the search. Correlations and
runner-up gaps are descriptive, in-sample objectives, not calibrated evidence
or uncertainties. No new solver points or physical interpolation are computed.
"""
import csv
import json
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'task2'))
from template_match import build_bank, fit, ch
from cascade_hunters.io import gate_to_nu


def main():
    bank = build_bank()
    rows = []
    for dataset, panel in [('wong2020', 'fig1c_low_res'), ('oh2021', 'fig1c')]:
        data = ch.load_experiment(dataset, panel)
        pe = dict(bias=data['bias'], gate=9.5*gate_to_nu(data['gate'], data['panel_meta']),
                  didv=data['didv'])
        result = fit(pe, bank, real=True)
        rows.append(dict(dataset=dataset, panel=panel, **result))
        print(dataset, panel, result, flush=True)
    # Compare measured angles only after both physical searches are fixed.
    for row in rows:
        data = ch.load_experiment(row['dataset'], row['panel'])
        row['theta_measured_after_fit'] = data['panel_meta'].get('twist_angle_deg')
    out = ROOT/'submission/results/real_template'
    out.mkdir(parents=True, exist_ok=True)
    with (out/'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out/'method.json').write_text(json.dumps(dict(
        panels=2, grid_points=len(bank[0]),
        selection='All 86 grid points screened with 9 frozen nuisance starts; four leaders refined.',
        physical_inputs='Spectra and published gate calibration; no CNN predictions or measured angles.',
        objective='Pearson correlation of column-normalized spectra, common |bias| <= 40 mV and |filling| <= 3.5; decimation by 2.',
        caveat='Approximate renderer, fixed orbital mixture, bounded local nuisance search and in-sample objective. Not a calibrated likelihood, unique recovery or an off-grid solver result.'
    ), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
