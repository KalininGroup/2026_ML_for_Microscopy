"""Synthetic calibration driver. The measured-data core remains hash-frozen.

For zero contrast, the Voronoi tessellation is only a latent construction;
the image has no grains and the truth count is zero.
"""
import csv
import argparse
import json
from pathlib import Path
import numpy as np
from analysis import HERE, SETTINGS, load_image, synthetic_image, write_csv
from scramble_test import count_method, scramble_test


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--max-trials',type=int,default=0,help='new trials to run in this piece; 0 means all remaining')
    args=parser.parse_args()
    a=load_image('HZO',1)
    b=load_image('HZO',1,direction='Backward')
    background=(a+b)/2
    noise=(a-b)/2
    checkpoint=HERE/'synthetic_trials.jsonl'
    results=[json.loads(line) for line in checkpoint.read_text().splitlines() if line] if checkpoint.exists() else []
    done={(r['size'],r['contrast'],r['trial']) for r in results}
    completed=0
    with checkpoint.open('a') as f:
        for size in (12,20,32):
            for contrast in (0,.5,1,2):
                for trial in range(20):
                    if (size,contrast,trial) in done:continue
                    seed=117000+size*1000+int(contrast*100)*20+trial
                    image,_,constructed_truth=synthetic_image(size,contrast,seed,background,noise)
                    truth=0 if contrast==0 else constructed_truth
                    count=count_method(image,'spacing',12)
                    test=scramble_test(image,lambda x:count_method(x,'spacing',12),n=40,seed=900000+size*1000+int(contrast*100)*20+trial)
                    positive=test['verdict']=='distinguishable from both controls'
                    err=abs(count-truth)/truth if truth else None
                    row={'size':size,'contrast':contrast,'trial':trial,'truth':truth,'count':count,
                         'relative_error':err,'positive':positive,'near_truth':bool(err is not None and err<=.2),
                         'phase_p':test['surrogates']['phase']['p'],'iaaft_p':test['surrogates']['iaaft']['p']}
                    f.write(json.dumps(row)+'\n');f.flush();results.append(row)
                    completed+=1
                    if trial%5==4:print('synthetic',size,contrast,trial+1,'/20',flush=True)
                    if args.max_trials and completed>=args.max_trials:
                        print('piece complete:',completed,'new trials;',len(results),'total',flush=True)
                        return
    examples=[]
    for size in (12,20,32):
        for contrast in (0,.5,1,2):
            image,_,constructed_truth=synthetic_image(size,contrast,117000+size*1000+int(contrast*100)*20,background,noise)
            truth=0 if contrast==0 else constructed_truth
            counts=[{'method':m,'setting':s,'value':count_method(image,m,s)} for m,s in SETTINGS]
            examples.append({'size':size,'contrast':contrast,'truth':truth,'counts':counts})
    (HERE/'synthetic_examples.json').write_text(json.dumps(examples,indent=2)+'\n')
    summary=[]
    for size in (12,20,32):
        for contrast in (0,.5,1,2):
            x=[r for r in results if r['size']==size and r['contrast']==contrast]
            if not x:continue
            row={'size_px':size,'contrast_x_background_sd':contrast,'n':len(x),
                 'scramble_positive_rate':float(np.mean([r['positive'] for r in x])),
                 'count_near_truth_rate':float(np.mean([r['near_truth'] for r in x])) if contrast else '',
                 'joint_rate':float(np.mean([r['positive'] and r['near_truth'] for r in x])) if contrast else '',
                 'median_count_error':float(np.median([r['relative_error'] for r in x])) if contrast else ''}
            summary.append(row)
    write_csv(HERE/'synthetic_summary.csv',summary)
    print('synthetic complete',len(results),'trials')

if __name__=='__main__':main()
