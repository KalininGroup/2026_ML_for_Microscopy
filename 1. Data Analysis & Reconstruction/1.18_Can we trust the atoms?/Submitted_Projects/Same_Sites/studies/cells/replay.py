"""Reproduce the analysis in an unused directory, preserving the original files."""
from pathlib import Path
import subprocess,sys,os
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from libcell import *
def main():
    if len(sys.argv)!=2:raise SystemExit('Pass an unused output path')
    destination=Path(sys.argv[1]).resolve()
    if destination.exists():raise SystemExit('Use a new folder')
    key=lock()
    for module in ('fixtures','mock','propose','evaluate'):
        subprocess.run([sys.executable,'-I','-B',str(here/(module+'.py'))],env={**os.environ,'CELL_OUT':str(destination)},check=True)
    ref=here/'results'
    if (ref/'scored.json').exists()and ref.resolve()!=destination:
        a=get(ref/'scored.json')
        b=get(ref/'seal.json')
        assert key==a['lock']==b['lock']and H(ref/'seal.json')==a['seal']
        files={**a['files'],**b['predictions']}
        for f,h in files.items():assert H(destination/f)==H(ref/f)==h,f
        print(len(files),'numerical files reproduced byte for byte')
if __name__=='__main__':main()
