"""Sensitivity to frequency discretization at fixed artificial broadening."""
import runpy,sys
from pathlib import Path
raw=runpy.run_path
def launch(path,*args,**kw):
    if Path(path).name=='sweep.py':
        sys.argv+=['--dw','0.125','--eta','0.25']
    return raw(path,*args,**kw)
runpy.run_path=launch
raw(str(Path(__file__).with_name('run_sweep.py')),run_name='__main__')
