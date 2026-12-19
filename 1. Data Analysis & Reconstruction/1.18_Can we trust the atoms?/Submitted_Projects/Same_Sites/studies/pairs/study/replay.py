"""Replay both comparisons in a separate directory, from saved coordinates and archived outputs."""
from pathlib import Path
import tempfile,sys,os,shutil,subprocess,hashlib,json
here=Path(__file__).parent.resolve()
orig=here/'outputs'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 target=Path(sys.argv[1]).resolve()
 if target.exists():raise FileExistsError('Specify a new, non-existing output folder')
 target.mkdir(parents=True)
 inp=here.parent/'evidence'
 if len(sys.argv)>2:inp=Path(sys.argv[2]).resolve()
 env=dict(os.environ,PAIR_OUTPUT=str(target),PAIR_EVIDENCE=str(inp))
 def call(*args):subprocess.run([sys.executable,'-I','-B','-X','utf8',*args],cwd=here,env=env,check=True)
 call('run.py','main')
 ext=orig/'external'
 src=target/'external'
 if (orig/'external-scored.json').exists():
    shutil.copytree(ext,src)
    for r in json.loads((src/'detector.json').read_bytes())['files']:
        assert digest(src/('points-'+r['id']+'.npz'))==r['points']
        assert digest(src/(r['id']+'.npz'))==r['source']
    call('predict.py','--external')
    call('score.py','--external')
    call('summarize_pair.py','--external')
 call('check.py')
 checks={}
 for p in sorted(orig.rglob('*')):
    if not p.is_file():continue
    k=p.relative_to(orig)
    if k.parts[0]=='external' or not (p.suffix in ('.csv','.npz')or p.name.endswith('metrics.json')):continue
    equal=digest(p)==digest(target/k)
    checks[k.as_posix()]=equal
 (target/'Replay-check.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
 print(sum(checks.values()),'of',len(checks),'numerical tables and arrays reproduced byte-for-byte')
 if not all(checks.values()):raise RuntimeError('See Replay-check.json. Rounding or archive formats may differ on other environments.')
if __name__=='__main__':main()
