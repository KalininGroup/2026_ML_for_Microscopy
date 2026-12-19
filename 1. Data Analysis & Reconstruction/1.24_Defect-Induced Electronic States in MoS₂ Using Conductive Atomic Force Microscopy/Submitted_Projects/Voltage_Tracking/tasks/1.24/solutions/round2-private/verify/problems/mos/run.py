import os
import runpy
from pathlib import Path

mode = runpy.run_path(os.environ.get('HILLCLIMB_SOLUTION', 'solution.py'))['MODE']
if mode not in ('auto', 'bounded', 'calibrated', 'medoid'):
    raise ValueError(mode)
Path('mode.txt').write_text(mode)
