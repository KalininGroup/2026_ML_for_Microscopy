"""Optional source and dependency comparison against the tested local simulator installation."""
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError
import hashlib, os, sys

HERE=Path(__file__).resolve().parent
TABLES={'MLM3':'MLM3-20261215.sha256','EDMORE':'EDMORE-pr11.sha256'}

def verify():
    if sys.version_info[:3]!=(3,12,12):
        raise ValueError('The recorded solver used CPython 3.12.12.')
    for parent in (HERE,*HERE.parents):
        if (parent/'mlm3/column_oracle').is_dir() or (parent/'vendor/talos-twin/tem_twin3').is_dir():
            raise ValueError('A nested simulator checkout could override the requested source. Move the kit to a clean directory.')
    pins=(HERE/'requirements-solver.txt').read_text().splitlines()
    for pin in pins:
        pkg,expected=pin.split('==')
        if version(pkg)!=expected:raise ValueError('Version mismatch for '+pkg)
    print('Recorded Python and',len(pins),'solver dependency versions matched.')
    for env,manifest in TABLES.items():
        path=Path(os.getenv(env,''))
        if not path.is_absolute() or not path.is_dir():
            raise ValueError('Set '+env+' to the absolute folder of the documented trusted checkout.')
        path=path.resolve()
        contents=(HERE/'legacy'/manifest).read_text().splitlines()
        for line in contents:
            h,relative=line.split('  ',1)
            source=path/relative
            if (not source.resolve().is_relative_to(path) or source.is_symlink() or not source.is_file()
                    or hashlib.sha256(source.read_bytes()).hexdigest()!=h):
                raise ValueError(env+' source mismatch at '+relative)
        print(env,len(contents),'selected public source files matched.')
    print('Static checks only. No simulator module imported. No connection or measurement.')

if __name__=='__main__':
    try:verify()
    except (OSError,ValueError,PackageNotFoundError) as e:
        print('Preflight unconfirmed.',str(e),file=sys.stderr)
        sys.exit(2)
