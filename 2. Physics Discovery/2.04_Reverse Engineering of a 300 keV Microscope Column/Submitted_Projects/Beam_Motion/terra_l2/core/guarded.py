"""Optional full-entry downstream check. Experimental, separate from primary solve."""
from pathlib import Path
from .solution import solve as primary
from .protocol import read
from .downstream import safeguard

def update(workdir):
    path=Path(workdir)
    new=path/'alternative'
    new.mkdir(exist_ok=False)
    safeguard(path/'camera',path/'output',new)
    return read(new/'guarded.json')

def solve(column,workdir,*,verbose=False):
    primary(column,workdir,verbose=verbose)
    return update(workdir)
