from pathlib import Path
import sys
import subprocess
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from comun import ROOT,read,write,sha,fingerprint

def register(repo):
    commit=subprocess.check_output(['git','log','-1','--format=%H','--','v6_corrector/README.md','v6_corrector/configs/protocolo.json'],cwd=repo,text=True).strip()
    if not commit:raise RuntimeError('Falta commit del protocolo')
    for name in ['README.md','configs/protocolo.json']:
        committed=subprocess.check_output(['git','show',f'{commit}:v6_corrector/{name}'],cwd=repo)
        if committed!=(ROOT/name).read_bytes():raise ValueError('README/protocolo difiere del commit registrado')
    result=dict(commit=commit,registered_at_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=fingerprint(read(ROOT/'configs/protocolo.json')),readme_sha256=sha(ROOT/'README.md'),training_started=False,real_training_labels=False)
    write(ROOT/'reports/preregistration.json',result);return result

if __name__=='__main__':
    print(register(sys.argv[1] if len(sys.argv)>1 else ROOT.parents[1]))
