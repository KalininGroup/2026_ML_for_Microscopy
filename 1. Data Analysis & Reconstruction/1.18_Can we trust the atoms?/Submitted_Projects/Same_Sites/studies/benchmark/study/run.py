"""Execute in subprocesses. No scores are opened by the prediction or selection functions."""
from pathlib import Path
import subprocess,sys,datetime,os,json,hashlib
root=Path(__file__).parent.resolve()
logs=root/'logs'
logs.mkdir(exist_ok=True)
def now():return datetime.datetime.now().astimezone().isoformat()
def stage(script,*args):
 label='-'.join([script,*args])
 path=logs/(label+'.txt')
 print(now(),label,flush=True)
 with path.open('x',encoding='utf8')as f:
  f.write(now()+'\n');f.flush()
  rc=subprocess.run([sys.executable,'-I','-B','-X','utf8',str(root/(script+'.py')),*args],stdout=f,stderr=subprocess.STDOUT).returncode
  f.write(now()+' exit '+str(rc)+'\n')
 if rc:raise SystemExit('See '+str(path))
if __name__=='__main__':
 stage('test_fixtures')
 stage('dry_run')
 stage('infer','dev')
 stage('score','dev')
 stage('risk','train')
 stage('infer','test')
 stage('risk','rank')
 stage('score','test')
 stage('queues')
 stage('summarize')
 stage('verify')
 print(now(),'completed',flush=True)
