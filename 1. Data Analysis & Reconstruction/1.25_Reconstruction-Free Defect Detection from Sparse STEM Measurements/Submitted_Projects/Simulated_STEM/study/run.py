#!/usr/bin/env python3
"""Fixed-mask sparse STEM. Offline physical readout, comparison and reproduction."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
CORE=ROOT/'core'
FRACTIONS=('10','15','17.5','20','25')
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'BLIS_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
sys.path.insert(0,str(CORE))


def verify_folder(folder):
    """Each small source manifest is self-contained and relative to its own directory."""
    manifest=folder/'SHA256SUMS'
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError('Missing or linked source manifest in '+folder.name)
    files=set()
    for row in manifest.read_text(encoding='utf-8').splitlines():
        expected,name=row.split('  ',1)
        path=folder/name
        if (path in files or path.is_symlink() or not path.is_file()
                or not path.resolve().is_relative_to(folder.resolve())):
            raise ValueError('Invalid source entry '+name)
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                raise ValueError('Source checksum mismatch for '+name)
        files.add(path)
    if not files:raise ValueError('Empty source manifest')
    return len(files)


def execute(path, *args):
    subprocess.run([sys.executable,'-IB',str(path),*map(str,args)],check=True)


def field_id(arg):
    if not arg.isascii() or not arg.isdecimal() or len(arg)>10 or int(arg)>=2**32:
        raise argparse.ArgumentTypeError('Use an integer from 0 through 4294967295')
    return int(arg)


def parser():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    commands=p.add_subparsers(dest='mode',required=True)
    def sub(name,help):
        return commands.add_parser(name,help=help,description=help,allow_abbrev=False)
    def output(q,detail):
        q.add_argument('--out',type=Path,required=True,help='New '+detail+', never overwritten')
    for name,help in [('demo','Compare both physical readers on a fixed analytical drawing.'),
                      ('benchmark','Mask, compare and score grouped full-resolution images.')]:
        q=sub(name,help)
        if name=='benchmark':
            q.add_argument('--manifest',type=Path,required=True,help='CSV with field_id,group,role,image,labels')
        output(q,'report directory')
        for key in ('review','false','miss','withdraw'):
            q.add_argument('--'+key+'-ms',type=float,default=0.,help='Optional illustrative cost per '+key)
        q.set_defaults(private_cnn=None)
    for name,help in [('mask','Write the exact Boolean sampling support.'),
                      ('packet','Read measured samples only and produce a diagnostic candidate list.')]:
        q=sub(name,help)
        q.add_argument('--fraction',choices=FRACTIONS,required=True,help='Measured percentage')
        q.add_argument('--field-id',type=field_id,required=True,help='Mask identifier fixed before acquisition')
        if name=='mask':output(q,'Boolean .npy file')
        else:
            q.add_argument('--input',type=Path,required=True,help='Observed float32 .npy with NaN elsewhere, or x,y,value CSV')
            q.add_argument('--arm',choices=('direct','completed','both'),default='both')
            q.add_argument('--library',type=Path,help='Trusted local C++ build folder. Only at 20%%.')
            output(q,'private .json file')
    q=sub('gates','Check whether a one-site list can pass the strict Continuous gate. No threshold is changed.')
    choice=q.add_mutually_exclusive_group()
    choice.add_argument('--fraction',choices=FRACTIONS,help='Filter the bundled cutoffs by measured percentage')
    choice.add_argument('--inspect-gate',type=float,help='Audit a hypothetical nonnegative gate only')
    q=sub('emseek','Replay both physical readers on 21 historical WSe2 simulations from your authorized copy.')
    q.add_argument('--images',type=Path,required=True)
    q.add_argument('--boxes',type=Path,required=True)
    output(q,'report directory')
    q=sub('compile','Build the optional accelerated reader for 20 percent using a local C++17 compiler.')
    output(q,'build directory')
    q=sub('verify','Check source fingerprints and run deterministic local regressions without study data.')
    q.add_argument('--library',type=Path,help='Also test an existing trusted native build')
    return p


def main():
    os.umask(0o077)
    if not __debug__:raise ValueError('Run with assertions enabled')
    args=parser().parse_args()
    verify_folder(CORE)
    if args.mode in ('compile','verify') or getattr(args,'library',None):
        verify_folder(ROOT/'optimized/source')
    if args.mode=='gates':
        import gates,json
        print(json.dumps(gates.report([args.fraction] if args.fraction else None,args.inspect_gate),
                         allow_nan=False,indent=2))
    elif args.mode=='verify':
        execute(CORE/'readers/test_preparation.py')
        execute(CORE/'readers/test_benchmark.py')
        execute(CORE/'emseek/check.py')
        execute(CORE/'regression.py',*(['--library',args.library] if args.library else []))
        execute(ROOT/'optimized/source/selftest.py',*(['--library',args.library] if args.library else []))
        print('PASS. No external inputs, trained weights or network access required.')
    elif args.mode=='compile':
        execute(ROOT/'optimized/source/build_kernel.py',args.out)
    elif args.mode=='emseek':
        execute(CORE/'emseek/replay.py','--images',args.images,'--boxes',args.boxes,'--out',args.out)
    else:
        import interface
        if args.mode=='mask':interface.mask(args)
        elif args.mode=='packet':interface.packet(args)
        elif args.mode in ('demo','benchmark'):interface.group(args)


if __name__=='__main__':
    try:
        main()
    except (ValueError, OSError, ArithmeticError, AssertionError, RuntimeError, KeyError,
            csv.Error, ImportError, EOFError, subprocess.SubprocessError) as e:
        print('Stopped.',str(e) or 'Validation failed.','Do not use incomplete output.',file=sys.stderr)
        raise SystemExit(2)
