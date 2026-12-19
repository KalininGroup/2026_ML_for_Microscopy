"""L2 engine. Full 52-variable modular inference through only free lens calls."""
from pathlib import Path
from .protocol import ROOT,read
from .pipeline import validate
from .controller import estimate
from .cut import cut
from .update import refresh

def solve(column,workdir,*,verbose=False):
    folder=Path(workdir)
    initial=estimate(column,folder,reads=289,mode='ratio',verbose=verbose)
    assert initial['acquisitions']==289
    out=folder/'output'
    refresh(folder/'camera',out,out)
    cut(out,out,validate(folder/'camera'))
    return read(out/'cut.json')
