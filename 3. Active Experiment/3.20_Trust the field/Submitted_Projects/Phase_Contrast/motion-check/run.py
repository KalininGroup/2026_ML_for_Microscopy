"""Compare fixed simulation estimators. No laboratory reporting or confidence overlay."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'

try:
    import numpy as np
    import scipy
    from scipy.fft import fft2
    import methods
    import local_phase
    import synthetic
except ImportError as exc:
    sys.exit('Load NumPy and SciPy from requirements.txt. '+str(exc))


SHAPE=(16,2,128,128)
LIMITS=dict(decision='withhold',authorized_tiles=0,quantitative_use=False,
            confidence_interval=None,hardware_claim=False,new_exposures=0)
PINS={
    'local_phase.py':'da3d2679f84865ef32dcf69db717b1888d4140185db0c30fab9a2dcbbf7e3d8b',
    'weights.npz':'6bb9b5370d00e9a7abdfac857d152ffa48aaee6822d8a6144e88693fa596c1c0',
    'observation.py':'c6ca7217435c1050a870c0ebee087da3447f46a65bc0f874d337dae45b9d82b7',
    'controls.py':'50ffe250d599be6d5704d97169b6a07c89f104244dd954ec42fd698dbf2d883b',
}
EVIDENCE={
    'summary.csv':'9022a0cf65f33a40ca53034743300cfcbf4846b17a64ec87b58cde4eb2df1bed',
    'paired.csv':'bac31ac480e3edc97f1b4e3cf79499661e80d112fc2ca0a74bfca920271435b6',
    'decision.json':'163c304d4967b49b42d17ab9e389361e70d2749d191a8fa8a80991b1e4fed481',
}


def checked(base,name,h):
    path=base/name
    if not path.is_file() or path.is_symlink():
        raise ValueError('Missing or linked fixed asset '+name)
    buf=path.read_bytes()
    if hashlib.sha256(buf).hexdigest()!=h:
        raise ValueError('Changed fixed asset '+name)
    return buf


def show_evidence():
    """Read only the three published aggregate files. No history is replayed."""
    items={k:checked(ROOT/'evidence',k,v).decode('utf8') for k,v in EVIDENCE.items()}
    decision=json.loads(items['decision.json'])
    scope=('native_changing','pulse','shift_changing','wave_pulse')
    rows=list(csv.DictReader(io.StringIO(items['summary.csv'])))
    results={(q['method'],q['population']):q for q in rows}
    if len(results)!=len(rows):
        raise ValueError('Duplicate aggregate row')
    print('Historical simulated maps meeting all phase and both slope bounds.')
    print('Every field used 16 object and 16 reference frames.')
    print(f"{'method':<25} {'native /640':>18} {'native pulse /320':>18} {'shifted /640':>18} {'shifted pulse /320':>18}")
    for name in methods.NAMES:
        chosen=[results[name,g] for g in scope]
        for q,n in zip(chosen,(640,320,640,320)):
            if (int(q['n'])!=n or int(q['object_frames'])!=16*n or int(q['reference_frames'])!=16*n
                    or int(q['valid'])+int(q['invalid'])!=n):
                raise ValueError('Inconsistent historical denominators')
        print(f"{name:<25}"+''.join(f"{int(q['valid']):19d}" for q in chosen))
    print('Columns show native change, native pulse, shifted change and shifted pulse.')
    print('Fitted and calibrated with',decision['setup_frames'],'new frames, excluding earlier model development.')
    print('The local network missed the prespecified primary claim.')
    print('Elliptic5 assumes three known evolution shapes. No single method wins everywhere.')
    print('These comparisons authorize no quantitative map or acquisition change.')


def read(path):
    """Accept exactly one C-order uint16 count stack without object deserialization."""
    p=Path(path)
    if p.is_symlink() or not p.is_file() or p.suffix!='.npy' or p.stat().st_size>1_060_000:
        raise ValueError('Expected one regular uncompressed uint16 .npy input up to 1,060,000 bytes.')
    with p.open('rb') as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise ValueError('Require a regular file.')
        version=np.lib.format.read_magic(f)
        if version==(1,0):
            shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        elif version==(2,0):
            shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError('Expected version 1 or 2 of the NumPy file format.')
        if shape!=SHAPE or fortran or dtype!=np.dtype('<u2'):
            raise ValueError('Require C-order, little-endian uint16 shape (16,2,128,128).')
        size=math.prod(SHAPE)*2
        raw=f.read(size+1)
        if len(raw)!=size:
            raise ValueError('Truncated array or trailing payload.')
    return np.frombuffer(raw,dtype='<u2').reshape(SHAPE).astype(np.uint16,copy=False)


def validate(raw):
    if (not isinstance(raw,np.ndarray) or np.ma.isMaskedArray(raw) or raw.dtype!=np.uint16
            or raw.shape!=SHAPE or not raw.flags.c_contiguous):
        raise ValueError('Expected a dense uint16 chronological pair sequence.')
    if (raw.max()>=65535 or np.any(raw.min((-2,-1))==raw.max((-2,-1)))):
        raise ValueError('Constant image or upper detector limit. Check the synthetic counts.')
    spectrum=np.abs(fft2(raw.astype(np.float64),workers=1,norm='forward'))
    dc=spectrum[:,:,0,0].copy()
    signal=spectrum[:,:,0,28].copy()
    spectrum[:,:,0,[0,28,-28]]=0
    if np.any(dc<=0) or np.any(signal<=1e-10*dc) or np.any(signal<=spectrum.max((-2,-1))):
        raise ValueError('Expected the horizontal 28-bin carrier in each exposure.')
    # A signed branch cannot be determined solely by comparing Fourier magnitudes.


def compare(raw,path,ramp,fixed,case=None):
    """Diagnostic arrays for one synthetic attempt. No labels or population are inputs."""
    if path not in ('raw','aligned','both'):
        raise ValueError('Choose raw, aligned or both observations.')
    if path!='aligned' and not fixed:
        raise ValueError('Raw pooling requires a verified fixed piston. Otherwise use aligned only.')
    if not math.isfinite(ramp) or not 0<=ramp<=10:
        raise ValueError('Require an independently known horizontal bound between 0 and 10 mrad.')
    validate(raw)
    for k,h in PINS.items():
        checked(ROOT,k,h)
    phases=methods.predict_one(raw,local_phase.load_weights(),methods.PATHS if path=='both' else (path,))
    selected=[name for name in methods.NAMES if path=='both' or name.startswith(path+'_')]
    arrays={}
    corrections={}
    for name in selected:
        phase=phases[name]
        arrays[name]=phase
        arrays[name+'_gradient_yx']=np.stack(np.gradient(phase))[:,8:120,8:120]
        baseline=phases[name.split('_',1)[0]+'_pool']
        delta=phase[8:120,8:120].astype('f8')-baseline[8:120,8:120]
        corrections[name]=float(1000*np.sqrt((delta*delta).mean()))
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ArithmeticError('A map or gradient is nonfinite.')
    header=dict(**LIMITS,status='simulation_diagnostic_only',example=case,
          input_kind='deterministic_noiseless_drawing' if case else 'caller_declared_simulation',
          frame_count=32,object_frames=16,reference_frames=16,
          object_counts_per_pixel=float(raw[:,0].sum()/16384),
          reference_counts_per_pixel=float(raw[:,1].sum()/16384),
          original_uint16le_sha256=hashlib.sha256(raw.astype('<u2',copy=False).tobytes()).hexdigest(),
          methods=selected,requested_path=path,diagnostic_rms_change_mrad=corrections,
          units='phase rad on 128 by 128, centered derivatives row-column rad/pixel on [8:120,8:120]',
          supplied_ramp_bound_mrad_per_64_columns=ramp,fixed_piston_declared=bool(fixed),
          learned_parameters_sha256=local_phase.WEIGHT_SHA,control_multipliers=methods.ALPHA,
          assumptions_verified_by_software=False,
          caveats=['No absolute phase, calibrated confidence, selected regions or instrument authorization.',
                   'Change from corresponding pool is not accuracy. No method is selected automatically.',
                   'Elliptic5 assumes the three native timing profiles. A pulse may invalidate the estimate.',
                   'Piston alignment cannot fix spatial drift or determine a differential reference ramp.'],
          python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__)
    return header,arrays


def save(dest,header,arrays,pairs):
    dest.mkdir(mode=0o700,exist_ok=False)
    if pairs is not None:
        with (dest/'pairs.npy').open('xb') as f:np.save(f,pairs,allow_pickle=False)
    buf=io.BytesIO()
    np.savez(buf,**arrays)
    b=buf.getvalue()
    with (dest/'estimates.npz').open('xb') as f:f.write(b)
    header['estimates_sha256']=hashlib.sha256(b).hexdigest()
    with (dest/'summary.json').open('x',encoding='utf8') as f:
        json.dump(header,f,indent=2,allow_nan=False)
        f.write('\n')


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub=p.add_subparsers(dest='mode',required=True)
    sub.add_parser('evidence',help='Show archived simulation comparisons only.')
    toy=sub.add_parser('demo',allow_abbrev=False,help='Deterministic algebraic software check.')
    toy.add_argument('--case',choices=synthetic.CASES,default='two_regions')
    toy.add_argument('--out',type=Path,help='Optional fresh destination for example and estimates.')
    s=sub.add_parser('compare',allow_abbrev=False,help='Run on a declared simulation only.')
    s.add_argument('input',type=Path,help='One chronological uint16 .npy count stack.')
    s.add_argument('--path',choices=('raw','aligned','both'),required=True)
    s.add_argument('--simulation',required=True,action='store_true',help='Confirm synthetic origin.')
    s.add_argument('--confirm-model',required=True,action='store_true',
                   help='Confirm timing, signed carrier, registration and other assumptions in README.md.')
    s.add_argument('--fixed-piston',action='store_true',help='Required for the raw or both paths.')
    s.add_argument('--ramp-bound-mrad',type=float,required=True,
                   help='Externally supported bound on horizontal coefficient over 64 columns, 0 through 10 mrad.')
    s.add_argument('--out',type=Path,required=True,help='New directory in an existing private parent.')
    a=p.parse_args()
    if not __debug__:raise ValueError('Enable Python assertions.')
    if a.mode=='evidence':
        show_evidence()
        return
    if a.out is not None and (a.out.exists() or a.out.is_symlink() or not a.out.parent.is_dir()):
        raise ValueError('Use a new output folder within an existing writable parent.')
    if a.mode=='demo':
        raw=synthetic.get(a.case)
        fixed=a.case in synthetic.examples.CASES
        path='both' if fixed else 'aligned'
        ramp,case=0.,a.case
    else:
        raw=read(a.input)
        path,ramp,fixed,case=a.path,a.ramp_bound_mrad,a.fixed_piston,None
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        header,arrays=compare(raw,path,ramp,fixed,case)
    if a.out is not None:
        save(a.out,header,arrays,raw if a.mode=='demo' else None)
    print(json.dumps(header,indent=2,allow_nan=False))


if __name__=='__main__':
    os.umask(0o077)
    try:
        main()
    except (ArithmeticError,AssertionError,ValueError,OSError,RuntimeError,TypeError,IndexError,
            KeyError,EOFError,AttributeError,RecursionError,csv.Error) as exc:
        print(json.dumps(dict(**LIMITS,status='refused',reason=str(exc) or type(exc).__name__)),file=sys.stderr)
        raise SystemExit(2)
