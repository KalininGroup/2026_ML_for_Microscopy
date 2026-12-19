"""P2_particle_diameter: Measure the loose particle diameter.

Practice challenge: try-hunt-particle-size   (scored version: hunt-particle-size -- NOT run by this launcher)
Thin launcher: runs hunt_particle_size.py unchanged, passing all arguments through.

  %run P2_particle_diameter.py                     locate / measure + checks, no answer
  %run P2_particle_diameter.py --submit-practice   send one practice answer if every check passes
"""
import os
import runpy
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_target = os.path.join(_here, 'hunt_particle_size.py')
if not os.path.exists(_target):
    print("hunt_particle_size.py is not ready yet (still being written).")
else:
    if _here not in sys.path:
        sys.path.insert(0, _here)
    sys.argv[0] = _target
    runpy.run_path(_target, run_name="__main__")
