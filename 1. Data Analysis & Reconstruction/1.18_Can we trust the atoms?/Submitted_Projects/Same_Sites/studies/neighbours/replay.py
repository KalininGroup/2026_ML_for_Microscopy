"""One replay to a new directory without touching existing research results."""
import subprocess,sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from shared import *

def replay():
    if len(sys.argv)!=2: raise SystemExit('Pass a new destination path')
    destination=Path(sys.argv[1]).resolve()
    if destination.exists(): raise SystemExit('Use a new folder')
    check()
    env={**os.environ,'EDGE_OUT':str(destination)}
    for script in ('fixtures','screen','rank','score'):
        subprocess.run([sys.executable,'-I','-B',str(here/(script+'.py'))],env=env,check=True)
    gold=here/'results'
    if (gold/'scored.json').exists()and destination!=gold:
        sealed=get(gold/'seal.json')
        report=get(gold/'scored.json')
        assert report['seal']==H(gold/'seal.json')
        assert report['lock']==sealed['lock']==H(here/'Lock.json')
        required={**sealed['files'],**report['files']}
        for f,h in required.items():assert H(gold/f)==h==H(destination/f),f
        print(len(required),'numerical files reproduced byte for byte')
if __name__=='__main__':replay()
