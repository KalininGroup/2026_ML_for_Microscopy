"""Challenge 5: sample, instrument or beam?   python classify.py  ->  predictions.csv, diagnostics.csv

1. beam, from physics and the logged conditions (what the dose does to this material):
     graphene above the ~86 kV knock-on threshold; apoferritin in ice beyond ~12 e/A^2 over the series (critical dose
     10-20 e/A^2); UiO-66 (radiolysis-sensitive MOF) always; Au, Si, SrTiO3 never at these doses.
2. instrument, from the images, after registering every frame to the logged stage moves:
     drift    the logged position is no longer a correlation maximum (lattice-safe: any lattice-equivalent peak counts)
     detector a column whose residual is fixed in detector coordinates
     knob     one step of the series changes the power spectrum (focus/astigmatism) or the image far more than all
              other steps (apoferritin: the 1->2 step is excluded, it changes in every series of the set)
3. otherwise sample.
"""
import csv, numpy as np
from feat2 import cases, labels, beam_rule
from feat3 import psd_steps, defects
from feat5 import pair_feats

T_GAP, T_COL, T_PSD, T_CHI, T_CHI2 = 0.10, 12.0, 6.0, 4.0, 2.0

def analyse(k):
    c = cases[k]; sp = c['specimen']
    dose = float(c['dose_e_per_A2_per_s']) * 10
    if beam_rule(c):
        why = {'mof': 'UiO-66 radiolysis', 'gr': 'knock-on above 86 kV', 'bio': 'dose %.0f e/A2 > critical' % dose}[sp]
        return dict(origin='beam', kind=why, onset=1, evidence='', sure='sure')
    P = pair_feats(k); gap = np.array([p['c_best'] - p['c_log'] for p in P])
    psd = psd_steps(k); chi = np.array([p['chi'] for p in P]); d = defects(k)
    steps = [i for i in range(len(psd)) if not (sp == 'bio' and i == 1)]
    if len(steps) < 2: steps = list(range(len(psd)))
    ps = psd[steps]; cs = chi[steps]
    i_psd = steps[int(ps.argmax())]; r_psd = ps.max() / max(np.sort(ps)[-2], 0.5)
    i_chi = steps[int(cs.argmax())]; srt = np.sort(cs)
    r_chi = srt[-1] / max(np.median(srt[:-1]), 1e-9) if len(srt) > 2 else 0.0; r_chi2 = srt[-1] / max(srt[-2], 1e-9)
    ev = 'gap %.3f col %.1f psd %.1f chi %.1f/%.1f' % (gap.max(), d['colz'], r_psd, r_chi, r_chi2)
    # deciding margin: the strongest criterion relative to its threshold (>1 = instrument)
    m = max(gap.max() / T_GAP, d['colz'] / T_COL, r_psd / T_PSD, min(r_chi / T_CHI, r_chi2 / T_CHI2))
    dmax = max(p['dist_nm'] for p in P)
    if 0.75 < dmax / 0.095 < 1.0 and max(p['c_best'] - p['c_log0'] for p in P) > T_GAP:
        m = max(m, 0.75)                     # a jump just inside the stage-readout tolerance
    sure = 'sure' if (m < 0.7 or m > 1.4) else 'not sure'
    ev += ' margin %.2f' % m
    if gap.max() > T_GAP:
        return dict(origin='instrument', kind='drift not in the stage log', onset=int(np.argmax(gap > T_GAP)) + 1, evidence=ev, sure=sure)
    if d['colz'] > T_COL:
        return dict(origin='instrument', kind='detector column defect', onset=0, evidence=ev, sure=sure)
    if r_psd > T_PSD:
        return dict(origin='instrument', kind='focus/astigmatism step (spectrum)', onset=i_psd + 1, evidence=ev, sure=sure)
    if r_chi > T_CHI and r_chi2 > T_CHI2:
        return dict(origin='instrument', kind='single-step change (knob)', onset=i_chi + 1, evidence=ev, sure=sure)
    return dict(origin='sample', kind='', onset=0, evidence=ev, sure=sure)

if __name__ == '__main__':
    rows = []
    for k in sorted(cases):
        r = analyse(k); r['case'] = k; rows.append(r)
    with open('predictions.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['case', 'origin'])
        for r in rows:
            if cases[r['case']]['split'] == 'test': w.writerow([r['case'], r['origin']])
    with open('diagnostics.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, ['case', 'split', 'specimen', 'origin', 'sure', 'truth', 'kind', 'onset', 'evidence']); w.writeheader()
        for r in rows:
            k = r['case']; w.writerow(dict(r, split=cases[k]['split'], specimen=cases[k]['specimen'], truth=labels.get(k, '')))
    dev = [r for r in rows if r['case'] in labels]
    print('dev accuracy %d/%d' % (sum(r['origin'] == labels[r['case']] for r in dev), len(dev)))
    from collections import Counter
    print('test predictions', Counter(r['origin'] for r in rows if cases[r['case']]['split'] == 'test'))
    print('test by specimen', sorted(Counter((cases[r['case']]['specimen'], r['origin']) for r in rows if cases[r['case']]['split'] == 'test').items()))
