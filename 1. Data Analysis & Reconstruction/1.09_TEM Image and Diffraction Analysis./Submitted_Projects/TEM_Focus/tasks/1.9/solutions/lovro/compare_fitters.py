"""1.9 part A: compare the CTF fitters on the same saved synthetic cases, split by dose.

Uses only saved fits (no new fitting): the TEM-view reference (ref_s*), our fitter (fit_h / fit_h1), each with the
+1.11 nm defocus bias that was calibrated on s0, and the arbitrated combination (comb_s*_corr; dev/comb_s*_ls uses
the least-squares objective). s1 was not used for any tuning. Scored with score.case_score (the official formula).
Writes compare_fitters.csv. Run: python compare_fitters.py
"""
import json, csv
from pathlib import Path
import numpy as np
from score import case_score

HERE = Path(__file__).resolve().parent
BIAS = 1.11
DOSES = ['50', '200', '1000', 'noise-free']
FITTERS = [('reference', 'ref_{s}.json', 0.0), ('reference + bias', 'ref_{s}.json', BIAS),
           ('ours', '{f}', 0.0), ('ours + bias', '{f}', BIAS),
           ('combined (corr)', 'comb_{s}_corr.json', 0.0), ('combined (ls)', 'dev/comb_{s}_ls.json', 0.0)]
OURS = {'s0': 'fit_h.json', 's1': 'fit_h1.json'}


def load(path, bias):
    out = {}
    for p in json.load(open(HERE / path)):
        p = dict(p); p['defocus_nm'] = p['defocus_nm'] + bias; out[p['case']] = p
    return out


def main():
    rows = []
    for s in ('s0', 's1'):
        truth = json.load(open(HERE / 'synth' / ('truth_%s.json' % s)))
        per = {}
        for name, pat, b in FITTERS:
            P = load(pat.format(s=s, f=OURS[s]), b)
            per[name] = {t['case']: case_score(P[t['case']], t) for t in truth}
            for d in DOSES + ['all']:
                ts = [t for t in truth if d == 'all' or str(t['dose']) == d]
                sc = np.array([per[name][t['case']] for t in ts])
                err = np.array([abs(P[t['case']]['defocus_nm'] - t['defocus_nm']) for t in ts])
                rows.append(dict(set=s, fitter=name, dose=d, n=len(ts), mean=round(float(sc.mean()), 1),
                                 fails=int((sc < 50).sum()), median_abs_ddf_nm=round(float(np.median(err)), 2)))
        # paired: combined vs reference + bias, per dose (wins / losses by more than 1 point)
        for d in DOSES:
            ts = [t['case'] for t in truth if str(t['dose']) == d]
            dif = np.array([per['combined (corr)'][c] - per['reference + bias'][c] for c in ts])
            rows.append(dict(set=s, fitter='combined vs reference+bias', dose=d, n=len(ts), mean=round(float(dif.mean()), 1),
                             fails='%d won / %d lost' % ((dif > 1).sum(), (dif < -1).sum()), median_abs_ddf_nm=''))
    with open(HERE / 'compare_fitters.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    for s in ('s0', 's1'):
        print('\n%s  mean score by dose (fails < 50)' % s)
        print('%-28s' % '' + ''.join('%16s' % d for d in DOSES + ['all']))
        for name in [n for n, _, _ in FITTERS] + ['combined vs reference+bias']:
            r = {x['dose']: x for x in rows if x['set'] == s and x['fitter'] == name}
            print('%-28s' % name + ''.join('%16s' % ('%s (%s)' % (r[d]['mean'], r[d]['fails']) if d in r else '') for d in DOSES + ['all']))


if __name__ == '__main__':
    main()
