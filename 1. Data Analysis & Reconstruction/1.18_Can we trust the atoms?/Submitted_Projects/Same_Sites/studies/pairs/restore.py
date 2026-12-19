"""Restore 6,000 tiny synthetic label files from a checked archive before CPU replay."""
import json,hashlib,zipfile,sys,subprocess
from pathlib import Path
here=Path(__file__).parent.resolve()
ev=here/'evidence'
study=here/'study'
files=json.loads((study/'Provenance/Compact-inputs.json').read_bytes())['files']
with zipfile.ZipFile(here/'ladder.zip')as bundle:
    members={n for n in files if n.startswith('atoms-ladder/')}
    assert len(members)==6000 and set(bundle.namelist())==members
    for n,h in files.items():
        p=(ev/n).resolve()
        if not p.is_relative_to(ev):raise ValueError(n)
        if n in members and not p.exists():
            buf=bundle.read(n)
            if hashlib.sha256(buf).hexdigest()!=h:raise ValueError(n)
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb')as f:f.write(buf)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise ValueError(n)
print('Verified all compact inputs',len(files),flush=True)
subprocess.run([sys.executable,'-I','-B','-X','utf8','check.py'],cwd=study,check=True)
if len(sys.argv)>1:
    subprocess.run([sys.executable,'-I','-B','-X','utf8','replay.py',str(Path(sys.argv[1]).resolve())],cwd=study,check=True)
