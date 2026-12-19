"""Run offline verification from an extracted Travel Limits repository."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))


def execute(rel,*args):
    subprocess.run([sys.executable,'-I','-B','-X','utf8',str(ROOT/rel),*args],cwd=ROOT,check=True)


def main():
    if not __debug__:
        raise SystemExit('Enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true',help='Also rerun every restricted one-wall path')
    args=parser.parse_args()
    try:
        import numpy
    except ImportError:
        raise SystemExit('Use the environment with requirements.txt installed. The verifier needs NumPy.')
    tests=unittest.defaultTestLoader.loadTestsFromNames(
        ['auditor.test_geometry','auditor.test_diagnose','limit_guard.test_guard'])
    if not unittest.TextTestRunner(verbosity=1).run(tests).wasSuccessful():
        raise SystemExit('Unit tests failed')
    execute('equal_tuning/verify.py')
    execute('bridge/check_bridge.py')
    execute('diagonal/provenance.py')
    execute('diagonal/verify.py')
    checked=json.loads((ROOT/'limit_guard'/'checked.json').read_bytes())
    assert checked['commands_sha256']==hashlib.sha256((ROOT/'limit_guard'/'commands.npz').read_bytes()).hexdigest()
    assert checked['recovered']==11125 and checked['previous_hits_lost']==11367
    if args.full:
        execute('limit_guard/replay_check.py')
        execute('diagonal/reference.py')
    print('Checks passed. Archived trajectories and software tests only.')


if __name__=='__main__':
    main()
