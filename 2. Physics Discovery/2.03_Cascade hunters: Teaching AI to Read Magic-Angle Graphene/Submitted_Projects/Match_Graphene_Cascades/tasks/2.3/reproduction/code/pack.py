"""Write organizer columns using the predeclared shortlist sensitivity scale."""
import csv,json,sys
from pathlib import Path
import numpy as np
from cascade_hunters.io import theory_index

PARAM=['theta','eps','w0w1']
def package(records,dest):
    bank={r['name']:np.array([r[k] for k in PARAM]) for r in theory_index()}
    with dest.open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['id',*PARAM,*[k+'_sigma' for k in PARAM]])
        for key,row in sorted(records.items()):
            costs=row['loss']; best=bank[row['choice']]
            loss=np.array(list(costs.values()))
            w=np.exp(-(loss-loss.min())/.02)
            delta=np.array([bank[n]-best for n in costs])
            sigma=np.maximum(np.sqrt(np.average(delta**2,axis=0,weights=w)),[.01,.5,.05])
            writer.writerow([key,*best,*[f'{s:.6f}' for s in sigma]])

if __name__=='__main__':
    package(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))
