"""One public free-lens entry point. No practice identifier or reference access."""
from pathlib import Path
import time
from .protocol import design,read
from .acquire import Record
from .pipeline import solve

def estimate(column,workdir,*,reads=289,mode='ratio',verbose=False):
    """Run the image inversion on the current pass and a fresh working directory."""
    if reads not in (222,289) or mode not in ('ratio','image'):
        raise ValueError('reads must be 222 or 289 and mode must be ratio or image')
    path=Path(workdir);path.mkdir(exist_ok=False,parents=True)
    start=time.monotonic()
    recorder=Record(column,path/'camera')
    for cmd in design()[:reads]:recorder.observe(cmd)
    recorder.finish(start)
    solve(path/'camera',path/'output',modes=(mode,),detail=verbose)
    return read(path/'output'/(mode+'.json'))
