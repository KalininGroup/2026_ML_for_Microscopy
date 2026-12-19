"""P9_cone_angle: Pillar sidewall (cone) angle, measurement.

Practice challenge: try-hunt-cone-angle   (scored version: hunt-cone-angle -- NOT run by this launcher)
Thin launcher: runs hunt_cone_angle.py unchanged, passing all arguments through.

  %run P9_cone_angle.py                     locate / measure + checks, no answer
  %run P9_cone_angle.py --submit-practice   send one practice answer if every check passes
"""
import os
import runpy
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_target = os.path.join(_here, 'hunt_cone_angle.py')
if not os.path.exists(_target):
    print("hunt_cone_angle.py is not ready yet (still being written).")
else:
    if _here not in sys.path:
        sys.path.insert(0, _here)
    sys.argv[0] = _target
    runpy.run_path(_target, run_name="__main__")
