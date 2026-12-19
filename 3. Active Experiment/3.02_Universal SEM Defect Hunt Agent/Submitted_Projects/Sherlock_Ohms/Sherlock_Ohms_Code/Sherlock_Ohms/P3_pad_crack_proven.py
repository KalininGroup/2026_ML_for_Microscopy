"""P3_pad_crack_proven: Midpoint of the pad crack -- the exact version that was CORRECT live at 17:50.

Practice challenge: try-hunt-pad-crack   (scored version: hunt-pad-crack -- NOT run by this launcher)
Thin launcher: runs hunt_pad_crack_proven.py unchanged, passing all arguments through.

  %run P3_pad_crack.py                     locate / measure + checks, no answer
  %run P3_pad_crack.py --submit-practice   send one practice answer if every check passes
"""
import os
import runpy
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_target = os.path.join(_here, 'hunt_pad_crack_proven.py')
if not os.path.exists(_target):
    print("hunt_pad_crack_proven.py is not ready yet (still being written).")
else:
    if _here not in sys.path:
        sys.path.insert(0, _here)
    sys.argv[0] = _target
    runpy.run_path(_target, run_name="__main__")
