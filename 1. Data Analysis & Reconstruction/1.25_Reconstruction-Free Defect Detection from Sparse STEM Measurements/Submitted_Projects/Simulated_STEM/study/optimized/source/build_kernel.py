"""Build a single portable CPU kernel locally. Use a new output directory."""
import sys,os,subprocess,shutil,hashlib,json,time,platform,sysconfig
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(output):
    if not __debug__:raise RuntimeError('Use Python without -O.')
    dest=Path(output).resolve()
    compiler=shutil.which('clang++') or shutil.which('g++')
    if compiler is None:raise RuntimeError('C++17 clang++ or g++ required')
    if sys.platform not in ('darwin','linux'):raise RuntimeError('Target macOS or Linux')
    dest.mkdir(mode=0o700)
    src=HERE/'sparse.cpp'
    dylib=dest/'reader.bin'
    flags=['-O3','-std=c++17','-ffp-contract=off','-fno-fast-math','-fPIC',
           '-dynamiclib' if sys.platform=='darwin' else '-shared']
    version=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0]
    t=time.perf_counter()
    subprocess.run([compiler,*flags,str(src),'-o',str(dylib)],check=True,timeout=60)
    receipt=dict(platform=sys.platform,machine=platform.machine(),compiler=version,flags=flags,seconds=time.perf_counter()-t,
                 source_sha256=sha(src),binary_sha256=sha(dylib))
    with (dest/'kernel.json').open('x') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt))
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('usage: python -IB build_kernel.py NEW_DIRECTORY')
    build(sys.argv[1])
