"""Optional, NOT needed for replay.py. Rebuilds data/cases.csv and data/rows.csv from the unpacked
simulation release (results/simulated/*.json and results/structures_allowed.json).
Usage: python3 extract_rows.py <release_dir> <out_dir>   (reads only those JSON files; no network)
Scores are rounded for compactness: s and j to 8 decimals, e (Hartree) to 6; seconds kept exact."""
import json, sys, os
rel, out = sys.argv[1], sys.argv[2]
allowed = json.load(open(os.path.join(rel, 'results', 'structures_allowed.json')))
cases = ['case,formula,smiles,allowed,true_k,true_key,seconds']
rows = ['case,k,key,s,e,j']
for i in range(12):
    r = json.load(open(os.path.join(rel, 'results', 'simulated', f'{i}.json')))
    key = lambda k: '-'.join(str(x) for x in k)
    cases.append(','.join([str(i), r['f'], r['smi'], str(allowed[str(i)]), str(r['true']), key(r['tk']), repr(r['sec'])]))
    for o in r['res']:
        for c in o['cands']:
            rows.append(','.join([str(i), str(o['k']), key(c['key']), f"{c['s']:.8f}", f"{c['e']:.6f}", f"{c['j']:.8f}"]))
os.makedirs(out, exist_ok=True)
open(os.path.join(out, 'cases.csv'), 'w', newline='').write('\n'.join(cases) + '\n')
open(os.path.join(out, 'rows.csv'), 'w', newline='').write('\n'.join(rows) + '\n')
