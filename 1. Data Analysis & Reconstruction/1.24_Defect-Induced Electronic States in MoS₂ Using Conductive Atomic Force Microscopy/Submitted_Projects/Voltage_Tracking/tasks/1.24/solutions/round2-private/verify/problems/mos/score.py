"""Recount an authorized saved fit with the active offline scientific environment."""
import json
import os
from pathlib import Path
import subprocess

mode = Path('mode.txt').read_text()
if mode not in ('auto', 'bounded', 'calibrated', 'medoid'):
    raise ValueError(mode)
root = Path(os.environ['MOS_ROOT'])
folder = Path(os.environ['MOS_RUNS']) / mode
source = Path(os.environ['MOS_INPUTS'])
output = subprocess.check_output([
    os.environ['MOS_PYTHON'], '-B', str(root / 'verify_outputs.py'), str(folder),
    str(source / 'field.npy'), str(source / 'historical.csv')], text=True)
report = json.loads(output.splitlines()[-1])
if report['mode'] != mode or report['omitted_t'] is not None:
    raise ValueError('Expected the full first-field fit in its own mode directory')
Path(os.environ['HILLCLIMB_RESULT']).write_text(json.dumps({'score': report['penalized_trace']}))
