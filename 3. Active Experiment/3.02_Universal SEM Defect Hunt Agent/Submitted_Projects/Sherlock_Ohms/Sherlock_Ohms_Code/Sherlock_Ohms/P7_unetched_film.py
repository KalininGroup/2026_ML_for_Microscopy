"""P7_unetched_film: Unetched film patch on the metalens (baseline scored 948).

Practice challenge: try-hunt-patch-unetched   (scored version: hunt-patch-unetched -- NOT run by this launcher)
Thin launcher: runs hunt_patch_unetched.py unchanged, passing all arguments through.

  %run P7_unetched_film.py                     locate / measure + checks, no answer
  %run P7_unetched_film.py --submit-practice   send one practice answer if every check passes
"""
import os
import runpy
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_target = os.path.join(_here, 'hunt_patch_unetched.py')
if not os.path.exists(_target):
    print("hunt_patch_unetched.py is not ready yet (still being written).")
else:
    if _here not in sys.path:
        sys.path.insert(0, _here)
    sys.argv[0] = _target
    runpy.run_path(_target, run_name="__main__")
