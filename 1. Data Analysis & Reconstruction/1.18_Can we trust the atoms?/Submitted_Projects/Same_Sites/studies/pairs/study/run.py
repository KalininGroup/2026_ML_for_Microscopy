"""One-shot execution. A fresh output location protects the earlier evidence."""
from pathlib import Path
import sys, subprocess
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from base import *
def stage(label,exe,cmd):
 log=out/'logs'/(label+'.txt')
 log.parent.mkdir(exist_ok=True,parents=True)
 print(stamp(),label,flush=True)
 with log.open('x',encoding='utf8')as f:
  print(stamp(),label,file=f,flush=True)
  code=subprocess.run([str(exe),'-I','-B','-X','utf8',str(root/cmd[0]),*cmd[1:]],stdout=f,stderr=subprocess.STDOUT).returncode
  print(stamp(),'exit',code,file=f)
 if code:raise SystemExit('Inspect '+str(log))
if __name__=='__main__':
 token=lock()
 branch=sys.argv[1]
 exe=sys.executable
 if branch=='main':
  stage('statistics',exe,['math_checks.py'])
  stage('fixtures',exe,['synthetic_checks.py'])
  stage('predictions',exe,['predict.py'])
  stage('scoring',exe,['score.py'])
  stage('summary',exe,['summarize_pair.py'])
 elif branch=='external':
  stage('register',exe,['external.py','setup'])
  r=get(out/'external/registration.json')
  if not (r['all_valid'] and r['aligned']):
   print('External registration insufficient. Stopped at the predeclared check.')
   raise SystemExit(2)
  stage('external-detectors',sys.argv[2],['external.py','forward'])
  stage('external-pairs',exe,['predict.py','--external'])
  stage('external-scoring',exe,['score.py','--external'])
  stage('external-summary',exe,['summarize_pair.py','--external'])
 else:raise ValueError('Choose main or external')
 assert token==lock()
 print(stamp(),branch,'complete')
