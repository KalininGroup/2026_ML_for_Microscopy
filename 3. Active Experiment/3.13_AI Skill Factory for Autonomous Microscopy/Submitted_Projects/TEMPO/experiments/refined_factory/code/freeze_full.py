"""Freeze only after development. Validation data never enters model prompts."""
from twin_repair import ROOT,ingest
import shutil,json,subprocess,hashlib,os
def digest(folder):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob('*.py'))}
def freeze():
    data=json.loads((ROOT/'aligned.json').read_text())
    row=data['tasks']['find_particles']['runs'][0]
    if row['seed']!=4 or not row['ok'] or row['error']:raise ValueError('Registered candidate needs development')
    export=ROOT/'frozen'
    shutil.copytree(ROOT/'registered',export)
    (ROOT/'manifest.json').write_text(json.dumps(digest(export),indent=2))
def validate(first=201,n=3):
    if not 201<=first<=first+n-1<=220:raise ValueError('Reserved validation partition only')
    export=ROOT/'frozen'
    if digest(export)!=json.loads((ROOT/'manifest.json').read_text()):raise ValueError('Skills changed')
    log=ROOT/f'validation-{first}.log'
    with log.open('x') as stream:
        subprocess.run(['bash','run.sh','--first-seed',str(first),'--seeds',str(n)],env={**os.environ,'SKILL_DIR':str(export),'TEAM_BENCH':'0'},stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=600+n*500)
    data=ingest(export,log)
    print(data['score'])
if __name__=='__main__':
    if not (ROOT/'frozen').exists():freeze()
    validate()
