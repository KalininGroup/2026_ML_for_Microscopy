"""Build a separate directory for optional experiments, leaving reference outputs intact."""
from pathlib import Path
import shutil, argparse, sys
HERE=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    p=parser.parse_args()
    dst=p.out.resolve()
    # List the packaged directories. Never descend into caches, installations or user files.
    packages='src study scripts tests audit crossview demo design evidence risk extension gpu interaction optical holdout compatibility landmarks linewidth robust families specificity replicate visuals results pathways restricted_eval reflection docs margins portability safeguard duo limit'
    if dst.exists() or any((HERE/k) in dst.parents for k in packages.split()):
        parser.error('Choose an unused directory, for example work/research')
    dst.mkdir(parents=True)
    for k in packages.split():
        shutil.copytree(HERE/k,dst/k,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc'))
    for k in ['run_all.sh','pytest.ini','FREEZE.json','real_predictions.csv','reproduce.py','DATA.sha256']:
        shutil.copyfile(HERE/k,dst/k)
    (dst/'.scratch-experiment').write_text('isolated rebuild\n')
    print('Working copy ready at',dst)
    print('Use this directory for optional computations. Keep a clean copy of the reference scores.')
if __name__=='__main__':main()
