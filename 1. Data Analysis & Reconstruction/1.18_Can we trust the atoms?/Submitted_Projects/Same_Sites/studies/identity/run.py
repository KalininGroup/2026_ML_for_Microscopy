"""One replay to a new directory. No API credentials, network or GPU needed."""
import os,sys,subprocess
from pathlib import Path
here=Path(__file__).parent.resolve()
dest=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else here/'outputs'
if dest.exists():raise FileExistsError('Specify a new output directory')
env=dict(os.environ,IDENTITY_OUT=str(dest))
for args in (['fixtures.py'],['simulation.py'],['pipeline.py','train'],['pipeline.py','predict'],['pipeline.py','score'],['summarize.py'],['mirror.py'],['check.py']):
    print('Running',*args,flush=True)
    subprocess.run([sys.executable,'-I','-B','-X','utf8',*args],cwd=here,env=env,check=True)
