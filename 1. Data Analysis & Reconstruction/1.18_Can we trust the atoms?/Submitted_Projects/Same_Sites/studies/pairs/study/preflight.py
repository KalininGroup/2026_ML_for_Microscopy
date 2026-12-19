from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import math_checks,synthetic_checks,mock
from base import *
print(math_checks.checks(),synthetic_checks.check())
mock.main()
assert sorted(dirs('UCParameterization'))==sorted(dirs('HAADF')) and len(dirs('HAADF'))==14
assert 'sm_10_0' in dirs('HAADF') and len(set(group(name) for name in dirs('HAADF')))==5
print(stamp(),'mixed filename and five composition mappings checked')
