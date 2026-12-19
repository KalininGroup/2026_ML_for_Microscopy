"""Verify the entry locally with the Python standard library. --full runs the supplied numerical checks."""
import sys,json,hashlib,csv,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent
def check():
 records=json.loads((d/'Files.json').read_text(encoding='utf8'))
 for f,digest in records.items():
  q=(d/f).resolve()
  if not q.is_relative_to(d) or not q.is_file() or hashlib.sha256(q.read_bytes()).hexdigest()!=digest:raise ValueError(f)
 print('Package hashes verified',len(records))
def run(folder,*args):
 subprocess.run([sys.executable,'-I','-B','-X','utf8',*args],cwd=folder,check=True)
if not __debug__:raise SystemExit('Run with assertions enabled.')
check()
if (d/'Inspect.html').exists():
 run(d/'evidence/atoms','check_package.py')
 run(d,'check_warnings.py')
 run(d,'recalculate.py')
 if '--full' in sys.argv:
  run(d/'evidence/atoms','audit.py','results')
  for f in ('atom_check.py','check_flags.py','check_warnings.py','recalculate.py','display.py'):run(d,f)
else:
 run(d/'evidence/sem','viewer.py','--check')
 for f in ('sem_check.py','shells.py','start_counts.py'):run(d,f)
 for f in ('replay_actions.py','reachability.py','sensitivity_check.py'):run(d/'screen',f)
check()
print('Finished. These are replay checks on saved evidence.')
