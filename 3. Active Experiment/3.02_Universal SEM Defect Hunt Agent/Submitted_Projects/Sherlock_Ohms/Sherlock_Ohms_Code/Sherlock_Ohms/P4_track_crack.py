"""P4_track_crack: Break in an M4 wire (ASIC stepped window).

Practice challenge: try-hunt-track-crack   (scored version: hunt-track-crack -- NOT run by this launcher)
Thin launcher: runs hunt_track_crack.py unchanged, passing all arguments through.

  %run P4_track_crack.py                     locate / measure + checks, no answer
  %run P4_track_crack.py --submit-practice   send one practice answer if every check passes
"""
import os
import runpy
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_target = os.path.join(_here, 'hunt_track_crack.py')
if not os.path.exists(_target):
    print("hunt_track_crack.py is not ready yet (still being written).")
else:
    if _here not in sys.path:
        sys.path.insert(0, _here)
    sys.argv[0] = _target
    runpy.run_path(_target, run_name="__main__")
