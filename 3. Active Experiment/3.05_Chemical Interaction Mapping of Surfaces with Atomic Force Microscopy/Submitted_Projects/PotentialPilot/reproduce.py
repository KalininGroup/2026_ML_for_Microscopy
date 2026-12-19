"""Regenerate scientific outputs and halt on failed validation."""
import os
import subprocess
import sys
import time
from pathlib import Path

if __name__=='__main__':
    for script in ['physics','gate','sensitivity','plot_gate','benchmark','audit','figures']:
        proc = subprocess.Popen([sys.executable,'-u',script+'.py'])
        print(time.ctime(),script,proc.pid,flush=True)
        if proc.wait():
            sys.exit(f'{script} failed')
    print(time.ctime(),'complete')
