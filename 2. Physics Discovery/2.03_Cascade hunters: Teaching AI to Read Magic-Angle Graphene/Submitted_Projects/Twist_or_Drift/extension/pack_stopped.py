"""Audit upstream sweeps which ended normally without writing a final solver state."""
import sys,json,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'design'))
from sweep_extension import pack
for parent in sys.argv[1:]:
    for path in sorted(Path(parent).glob('th*/execution.json')):
        folder=path.parent
        if (folder/'finished.json').exists():continue
        d=json.loads(path.read_text())
        if d['exit_code']!=0:continue
        assert 'all attempts failed, stopping the sweep' in (folder/'progress.log').read_text()
        t,e,r=map(int,re.fullmatch(r'th(\d+)_e(\d+)_r(\d+)',folder.name).groups())
        pack(folder,t/100.,e,r/10.,11.6)
