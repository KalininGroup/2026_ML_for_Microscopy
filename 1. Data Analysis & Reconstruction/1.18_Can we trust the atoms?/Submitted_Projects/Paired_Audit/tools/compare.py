"""Compare a fresh run against the archived predictions, without comparing run time.
The output distinguishes identical numeric decisions from byte-for-byte reproduction.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT
"""
import bootstrap_paths
from pathlib import Path
import argparse, csv, json
import numpy as np
from study.pipeline import sha,load_json
from study.model import ARMS

def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def compare(expected, actual, stages):
    same = lambda rel: sha(actual/rel) == sha(expected/rel)
    report = {'fit_file_identical': same('pilot/readout.json'), 'stages': {}}
    for stage in stages:
        a, b = expected/stage, actual/stage
        p, q = (load_json(x/'analysis.json') for x in [a,b])
        r, s = (load_json(x/'csv_checks.json') for x in [a,b])
        for method in ARMS:
            for g in (p,q):
                del g['methods'][method]['timing_ms']
        ta, tb = (read(x/'images.csv') for x in [a,b])
        for row in ta+tb:
            for key in list(row):
                if key.startswith('ms_'):
                    del row[key]
        with np.load(a/'columns.npz',allow_pickle=False) as ca, np.load(b/'columns.npz',allow_pickle=False) as cb:
            arrays_same = ca.files == cb.files and all(
                np.array_equal(ca[k],cb[k],equal_nan=True) for k in ca.files)
        report['stages'][stage] = {
            'images': q['images'],
            'predictions_identical': {m:r[m]['sha256']==s[m]['sha256']==sha(b/(m+'.csv')) for m in ARMS},
            'all_column_arrays_identical': arrays_same,
            'image_rows_identical_excluding_timing': ta==tb,
            'analysis_identical_excluding_timing': p==q,
            'counts_at_half_identical': all(
                p['methods'][m]['at_50']['failures']==q['methods'][m]['at_50']['failures'] for m in ARMS),
            'point_counts_identical': all(
                p['methods'][m]['points_90']['flagged_unmatched']==q['methods'][m]['points_90']['flagged_unmatched']
                for m in ARMS),
            'scorer_parity': all(s[m]['all_images_equal'] and s[m]['curve_equal'] for m in ARMS)}
    if 'experimental' in stages:
        report['paired_tables_identical'] = all(same('pairs/'+x) for x in (
            'by_image.csv','detections.csv','metrics.csv','references.csv','summary.json'))
    if 'test' in stages:
        report['decision_identical']=load_json(expected/'decision.json')==load_json(actual/'decision.json')
    def passed(x):
        if isinstance(x,dict):
            return all(passed(v) for k,v in x.items() if k!='images')
        return x is True
    report['exact_reproduction_excluding_timing'] = passed(report)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path,help='Fresh output including all prediction CSVs')
    p.add_argument('--expected',type=Path,default=bootstrap_paths.ROOT/'results')
    p.add_argument('--stages',nargs='+',choices=['pilot','test','experimental','wei'],default=['pilot','test','experimental'])
    p.add_argument('--save',type=Path)
    p.add_argument('--strict',action='store_true',help='Exit nonzero on any numeric or CSV discrepancy, including roundoff.')
    args=p.parse_args()
    result=compare(args.expected,args.out,args.stages)
    text=json.dumps(result,indent=2,allow_nan=False)
    print(text)
    if args.save:
        args.save.write_text(text+'\n',encoding='utf-8')
    if args.strict and not result['exact_reproduction_excluding_timing']:
        raise SystemExit('Exact comparison failed. Review precision, library versions and source hashes.')

if __name__=='__main__':main()
