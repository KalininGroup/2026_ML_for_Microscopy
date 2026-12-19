"""Read only the authorized, pinned aggregate fitting grid. No assay histories or labels."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PIN='05edb4d4d5bed696cfb0d76230c67bd651657c266402ace2722311d56837635b'
NAMES=('ridge','wiener','hard','multiscale4','multiscale5','template4','template5','elliptic4','elliptic5')
GRID=(0,.025,.05,.075,.1,.125,.15,.175,.2,.3,.4,.5,.6,.7,.8,.9,1.)
EXPECTED={'multiscale4':.8,'template5':1.,'elliptic5':1.}


def main(f):
    assert __debug__ and os.getpriority(os.PRIO_PROCESS,0)>=19
    assert f.is_file() and not f.is_symlink()
    raw=f.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==PIN
    rows=list(csv.DictReader(raw.decode('utf8').splitlines()))
    assert len(rows)==len(GRID)*len(NAMES)*2
    fixed=json.loads((HERE/'scales.json').read_bytes())
    for path in ('raw','aligned'):
        for name,scale in zip(NAMES,fixed[path],strict=True):
            series=[r for r in rows if r['observation']==path and r['control']==name]
            assert tuple(float(r['factor']) for r in series)==GRID
            best=min((float(r['mean_moving_error']),float(r['factor']))
                     for r in series if r['supported']=='True')
            assert best[1]==scale
            if name in EXPECTED:
                assert scale==EXPECTED[name]
                print(path,name,scale)
    print('PASS supported-grid minimizers at both paths. No evaluation file used.')


if __name__=='__main__':main(Path(sys.argv[1]))
