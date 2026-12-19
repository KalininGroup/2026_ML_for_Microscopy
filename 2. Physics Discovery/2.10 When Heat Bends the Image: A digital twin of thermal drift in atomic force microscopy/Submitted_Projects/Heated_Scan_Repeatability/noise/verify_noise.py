"""Check saved inputs, realized motion, conditional bounds and paired resamples."""
from pathlib import Path
import subprocess, sys
if __name__=="__main__":
    subprocess.run([sys.executable,'-IB',str(Path(__file__).parent/'audit/audit18.py')],check=True)
