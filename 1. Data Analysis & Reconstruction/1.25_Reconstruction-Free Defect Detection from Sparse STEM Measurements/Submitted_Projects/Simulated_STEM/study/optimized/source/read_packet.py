"""Replay one locally recorded 20% 1024-square masked float32 packet or the deterministic fixture."""
import sys,argparse,json,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import readers20 as r
import fixture
import numpy as np

def saved(path,key):
    if path.suffix.lower()!='.npy' or path.is_symlink() or not path.is_file() or path.stat().st_size>5_000_000:
        raise ValueError('Use an ordinary float32 .npy file under 5 MB')
    z=np.load(path,allow_pickle=False,max_header_size=4096)
    if type(z)!=np.ndarray:raise ValueError('One uncompressed .npy array required')
    return z,r.prescribed(key)
def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('demo','packet'))
    parser.add_argument('--input',type=Path)
    parser.add_argument('--field-id',type=int)
    parser.add_argument('--arm',choices=('direct','completed','both'),default='both')
    parser.add_argument('--library',type=Path,help='Directory with a trusted local compilation. Omit to use the reference backend.')
    parser.add_argument('--out',type=Path,help='Optional new output filename for private numerical diagnostics')
    args=parser.parse_args()
    if not __debug__:parser.error('Use Python without -O')
    if args.mode=='demo':
        if args.input is not None or args.field_id is not None:parser.error('The demo is self contained')
        z,m=fixture.packet()
    else:
        if args.input is None or args.field_id is None:parser.error('Packet mode needs --input and --field-id')
        z,m=saved(args.input,args.field_id)
    engine=r.Native(args.library) if args.library else None
    report=dict(backend='native' if engine else 'reference',source=args.mode,positions=int(m.sum()),
                comparison_only=True,quantitative_authorization=False,outputs={})
    for arm in ('direct','completed') if args.arm=='both' else (args.arm,):
        q=r.read(z,m,arm,engine)
        report['outputs'][arm]={k:v for k,v in q.items() if k not in ('xy','scores','order','image')}
    if args.out:
        with args.out.open('x') as f:json.dump(report,f,allow_nan=False,indent=1)
    for q in report['outputs'].values():
        q.pop('ranked',None);q.pop('reported',None)
    print(json.dumps(report,allow_nan=False,indent=1))
if __name__=='__main__':
    try:main()
    except (OSError,ValueError,RuntimeError,ArithmeticError,AssertionError,KeyError) as e:
        print('Withheld.',str(e) or 'Numerical or integrity failure.',file=sys.stderr);raise SystemExit(2)
