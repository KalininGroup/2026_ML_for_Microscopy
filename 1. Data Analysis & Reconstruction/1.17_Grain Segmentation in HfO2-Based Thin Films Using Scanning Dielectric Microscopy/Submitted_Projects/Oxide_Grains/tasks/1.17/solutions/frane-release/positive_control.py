"""Independent synthetic validation of threshold+distance 12 px counter."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from analysis import HERE, load_image, synthetic_image, write_csv
from scramble_test import count_method, scramble_test


def main():
    manifest=json.loads((HERE/'positive_control_freeze.json').read_text())
    for name,digest in manifest['sources'].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'positive-control freeze mismatch: {name}')
    p=argparse.ArgumentParser()
    p.add_argument('--max-trials',type=int,default=0)
    args=p.parse_args()
    f=load_image('HZO',1); b=load_image('HZO',1,direction='Backward')
    background=(f+b)/2; noise=(f-b)/2
    checkpoint=HERE/'positive_control_trials.jsonl'
    rows=[json.loads(line) for line in checkpoint.read_text().splitlines() if line] if checkpoint.exists() else []
    done={(r['size'],r['contrast'],r['trial']) for r in rows}
    new=0
    with checkpoint.open('a') as out:
        for size in (12,20,32):
            for contrast in (0,.5,1,2):
                for trial in range(1,21):
                    if (size,contrast,trial) in done: continue
                    seed=117000+size*1000+int(contrast*100)*20+trial
                    image,_,constructed=synthetic_image(size,contrast,seed,background,noise)
                    truth=0 if contrast==0 else constructed
                    count=count_method(image,'threshold',12)
                    test=scramble_test(image,lambda a:count_method(a,'threshold',12),n=40,seed=910000+size*1000+int(contrast*100)*20+trial)
                    positive=test['verdict']=='distinguishable from both controls'
                    error=abs(count-truth)/truth if truth else None
                    row={'size':size,'contrast':contrast,'trial':trial,'truth':truth,'count':count,
                         'relative_error':error,'positive':positive,'near_truth':bool(error is not None and error<=.2),
                         'phase_p':test['surrogates']['phase']['p'],'iaaft_p':test['surrogates']['iaaft']['p']}
                    out.write(json.dumps(row)+'\n');out.flush();rows.append(row);new+=1
                    if trial%5==0:print('positive control',size,contrast,trial,'/20',flush=True)
                    if args.max_trials and new>=args.max_trials:
                        print('piece complete:',new,'new;',len(rows),'total',flush=True)
                        return
    summary=[]
    for size in (12,20,32):
        for contrast in (0,.5,1,2):
            x=[r for r in rows if r['size']==size and r['contrast']==contrast]
            summary.append({'size_px':size,'contrast_x_background_sd':contrast,'n':len(x),
                            'scramble_positive_rate':float(np.mean([r['positive'] for r in x])),
                            'count_near_truth_rate':float(np.mean([r['near_truth'] for r in x])) if contrast else '',
                            'joint_rate':float(np.mean([r['positive'] and r['near_truth'] for r in x])) if contrast else '',
                            'median_count_error':float(np.median([r['relative_error'] for r in x])) if contrast else ''})
    write_csv(HERE/'positive_control_summary.csv',summary)
    print('positive control complete',len(rows),'trials')

if __name__=='__main__':main()
