"""Recompute the matched mask comparison in a temporary directory, using the shipped models."""
from pathlib import Path
import tempfile,sys,os
root=Path(__file__).parent.resolve()
sys.path.insert(0,str(root/'code'))
for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[env]='1'
import branch_run,scored
import numpy as np,pandas as pd
def main():
    if not __debug__:raise SystemExit('Enable assertions')
    with tempfile.TemporaryDirectory()as d:
        branch_run.B=scored.B=scored.A=Path(d)
        scored.OUT=root/'results/focus'
        for v in branch_run.VOLS:
            print(branch_run.simulate(v),flush=True)
        # Run in the current process to keep all outputs in temporary storage.
        class Serial:
            def __init__(self,*args):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def map(self,fn,items):return map(fn,items)
        scored.ProcessPoolExecutor=Serial
        scored.summarize()
        t=pd.read_csv(Path(d)/'overall.csv')
        other=pd.read_csv(root/'results/agreement/overall.csv')
        assert t.columns.tolist()==other.columns.tolist()and t.stratum.equals(other.stratum)
        np.testing.assert_allclose(t.select_dtypes('number'),other.select_dtypes('number'),rtol=0,atol=1.e-12)
        print('Matched comparisons reproduced')
if __name__=='__main__':main()
