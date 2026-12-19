"""Rebuild all publication-size figures from verified aggregate tables on one CPU thread."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import evidence


def build(destination, scalar_dir, check=False):
    out=Path(destination)
    if check and not out.is_dir():
        raise ValueError('Verify an existing figures directory with --check.')
    if not check and out.exists() and (out.is_symlink() or not out.is_dir() or any(out.iterdir())):
        raise ValueError('Choose an empty directory. The script preserves existing figures.')
    if not check:out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='holography-figure-',dir=None if check else out) as stage:
        tmp=Path(stage)
        os.environ['MPLCONFIGDIR']=str(tmp/'settings')
        for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
            os.environ[name]='1'
        import plates
        data=evidence.plot_data(scalar_dir)
        for k,rows in data.items():
            (tmp/(k+'.csv')).write_bytes(evidence.emit(rows))
        for draw in (plates.ambiguity,plates.phase,plates.reporting,plates.acquisition,plates.reference,plates.scalar):
            n=draw(tmp,data)
            print(f'{draw.__name__} verified {n} labels')
        items=sorted(q for q in tmp.iterdir() if q.is_file())
        assert len(items)==20
        if check:
            changes=[p.name for p in items if not (out/p.name).is_file() or p.read_bytes()!=(out/p.name).read_bytes()]
            if changes:raise ValueError('Rebuild output differs for '+', '.join(changes)+'. Check the library pins and fonts.')
        else:
            for item in items:
                with (out/item.name).open('xb') as dst:dst.write(item.read_bytes())
        print('PASS six PNG/SVG figure pairs and eight numeric tables.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=BASE/'figures',help='New output directory, or existing reference for --check')
    p.add_argument('--check',action='store_true',help='Compare all rebuilt assets byte for byte with --output')
    p.add_argument('--scalar-dir',type=Path,default=evidence.SCALAR_DIR,help='Path to the verified seven-file scalar evidence copy')
    args=p.parse_args()
    if not __debug__:p.error('Keep assertions enabled.')
    build(args.output,args.scalar_dir,args.check)
