#!/usr/bin/env python3
"""Review saved centroid triples on one common detector grid. No inference engine or device."""
import sys,os,json,argparse,csv
from pathlib import Path
from decimal import Decimal
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from offline.positions import measure

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('csv',type=Path)
    p.add_argument('--planned',type=int,required=True,help='independently planned number of complete trials')
    p.add_argument('--limit-um',required=True,help='positive tolerance in micrometres')
    p.add_argument('--confirmed-grid',action='store_true',required=True,help='common axes, scale, magnification and origin verified independently')
    p.add_argument('--output',type=Path,help='new .json outside this build')
    args=p.parse_args()
    result=measure(args.csv,args.planned,args.limit_um)
    out=json.dumps(result,indent=2,default=lambda x:format(x,'.12g') if isinstance(x,Decimal) else str(x))
    if args.output:
        if args.output.suffix.lower()!='.json' or args.output.resolve().is_relative_to(ROOT):
            raise ValueError('Choose a new .json outside the build.')
        with args.output.open('x',encoding='utf-8') as f:f.write(out+'\n')
    print(out)
if __name__=='__main__':
    os.umask(0o077)
    try:main()
    except (ValueError,ArithmeticError,OSError,csv.Error) as exc:
        print('Review withheld.',str(exc),file=sys.stderr)
        sys.exit(2)
