"""P8_gap_particle: Sub-um particle in a MEMS comb-finger gap.

Practice challenge: try-hunt-gap-particle   (scored version: hunt-gap-particle -- NOT run by this launcher)
Thin launcher: runs hunt_gap_particle.py unchanged, passing all arguments through.

  %run P8_gap_particle.py                     locate / measure + checks, no answer
  %run P8_gap_particle.py --submit-practice   send one practice answer if every check passes
"""
import os
import runpy
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_target = os.path.join(_here, 'hunt_gap_particle.py')
if not os.path.exists(_target):
    print("hunt_gap_particle.py is not ready yet (still being written).")
else:
    if _here not in sys.path:
        sys.path.insert(0, _here)
    sys.argv[0] = _target
    runpy.run_path(_target, run_name="__main__")
