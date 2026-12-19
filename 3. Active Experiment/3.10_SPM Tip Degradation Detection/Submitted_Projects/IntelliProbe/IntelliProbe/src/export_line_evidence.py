#!/usr/bin/env python3
"""Export human-readable causal line scores and final classification evidence.

Reads only the inference-produced .npz sidecars. Does not train, change
predictions, read labels, backdate an alarm, or masquerade scores as calibrated
probabilities. Works on official or practice results.
"""
import argparse,csv,gzip
from pathlib import Path
import numpy as np

THRESHOLD=0.9181191998381129
CLASSES=('clean','gradual_blunting','abrupt_fracture','double_tip','debris_pickup')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sidecars',type=Path,help='Folder ending in _lines from run_intelliprobe.py')
    parser.add_argument('--out',type=Path,default=Path('IntelliProbe_Line_Evidence'))
    args=parser.parse_args()
    export_evidence(args.sidecars,args.out)

def export_evidence(sidecars,out):
    paths=sorted(Path(sidecars).glob('*.npz'))
    if not paths: raise SystemExit('No NPZ inference sidecars found.')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    lineout=out/'line_scores.csv.gz'; summary=out/'class_evidence.csv'
    columns=['scan_id','line_zero_based','alarm_score','threshold','first_alarm_crossing',
             *[f'prefix_p_{c}' for c in CLASSES]]
    final_columns=['scan_id','onset_line','alarm_coupled_class','independent_class',
                   *[f'final_p_{c}' for c in CLASSES]]
    with gzip.open(lineout,'wt',newline='',encoding='utf-8') as g,summary.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(g);v=csv.writer(f);w.writerow(columns);v.writerow(final_columns)
        for path in paths:
            with np.load(path,allow_pickle=False) as z:
                score=np.asarray(z['alarm_score'],float);p=np.asarray(z['class_probabilities'],float)
                q=np.asarray(z['final_probability'],float);on=int(z['onset_line']);cl=int(z['predicted_class'])
                if score.shape!=(1024,) or p.shape!=(1024,5) or q.shape!=(5,):
                    raise ValueError(f'{path}: unexpected sidecar shapes')
                if not (np.isfinite(score).all() and np.isfinite(p).all() and np.isfinite(q).all()):
                    raise ValueError(f'{path}: nonfinite evidence')
                if not np.allclose(q.sum(),1,atol=1e-4) or not np.allclose(p.sum(axis=1),1,atol=1e-4):
                    raise ValueError(f'{path}: class evidence is not normalized')
                crossings=np.flatnonzero(score>=THRESHOLD)
                first=int(crossings[0]) if len(crossings) else -1
                if first!=on:raise ValueError(f'{path}: alarm does not match first threshold crossing')
                if 'independent_class' in z and int(z['independent_class'])!=int(q.argmax()):raise ValueError(f'{path}: independent class disagrees with final probability argmax')
                for i in range(len(score)):
                    w.writerow([path.stem,i,format(score[i],'.12g'),THRESHOLD,int(i==on),
                                *[format(x,'.12g') for x in p[i]]])
                v.writerow([path.stem,on,CLASSES[cl],CLASSES[int(q.argmax())],
                            *[format(x,'.12g') for x in q]])
    print(f'{len(paths)} scans, {len(paths)*1024} line rows exported to {lineout}')
    print(f'Final class probabilities and diagnostic independent class: {summary}')
    print('The alarm score is a causal common-threshold score, not a calibrated probability.')
if __name__=='__main__':main()
