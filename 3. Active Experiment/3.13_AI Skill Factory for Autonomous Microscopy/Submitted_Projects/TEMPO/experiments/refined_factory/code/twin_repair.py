"""Score frozen drafts, request bounded changes for failures and retain only measured gains."""
from pathlib import Path
import json,sys,os,shutil,subprocess,tempfile
from claude_model import complete
from synthesize import ROOT
# Name, literal in trusted simulator adapter, allowed range
KNOBS={
 'find_particles':[('round diameter scale','cd = d * 0.86',.72,1.18),('needle diameter scale','cd = d * 0.8\n',.65,1.05),('contrast threshold','threshold=5.',3.,8.)],
 'raster_count':[('threshold','threshold=12.',7.,17.),('filter sigma','sigma=5.',3.,7.)],
 'center_c2_aperture':[('retry magnification','nominal-8000',5000,10000),('beam threshold fraction','99.95)*.48',.38,.65)],
 'eucentric_height':[('first tilt radians','[.004,',.002,.006),('blur sigma','astype(float),1.5',1.,3.)],
 'tem_autofocus':[('illumination','intensity=.50',.46,.55),('exposure','512,.2)',.15,.45)]}
def modify(src,t,values):
    if type(values)!=list or len(values)!=len(KNOBS[t]):raise ValueError('wrong number of settings')
    import re
    for (name,lit,lo,hi),val in zip(KNOBS[t],values):
        if type(val) not in (int,float) or not lo<=val<=hi:raise ValueError(name)
        if src.count(lit)!=1:raise ValueError('unrecognised adapter '+name)
        m=list(re.finditer(r'\d+\.?\d*|\.\d+',lit))[-1]
        src=src.replace(lit,lit[:m.start()]+str(float(val))+lit[m.end():])
    compile(src,t,'exec')
    return src
def trial(folder,log,first,n,tasks):
    if not 1<=first<=first+n-1<=60:raise ValueError('development only')
    with log.open('x') as f:
        subprocess.run(['bash','team.sh','--first-seed',str(first),'--seeds',str(n),'--tasks',*tasks],
          env={**os.environ,'SKILL_DIR':str(folder)},stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300+150*n*len(tasks))
    return ingest(folder,log)
def ingest(folder,log):
    actual=Path(log.read_text().splitlines()[0])/'skills'
    for p in folder.glob('*.py'):
        if p.read_bytes()!=(actual/p.name).read_bytes():raise ValueError('version mismatch')
    raw=(actual/'result.json').read_bytes()
    log.with_suffix('.json').write_bytes(raw)
    return json.loads(raw)
def grade(task):
    return sum(bool(r['ok'] and not r['error']) for r in task['runs']),task['score']
def improves(best,result):
    if best['tasks'].keys()!=result['tasks'].keys():raise ValueError('incomparable tasks')
    gains=[grade(result['tasks'][t])[0]-grade(best['tasks'][t])[0] for t in best['tasks']]
    return min(gains)>=0 and max(gains)>0

def optimize(folder,work,first,n,tasks,initial=None):
    work.mkdir(exist_ok=False)
    winner=work/'export'
    shutil.copytree(folder,winner)
    initial=initial or trial(folder,work/'initial.log',first,n,tasks)
    if set(initial['tasks'])!=set(tasks):raise ValueError('task mismatch')
    for t in tasks:
        if [r['seed'] for r in initial['tasks'][t]['runs']]!=list(range(first,first+n)):raise ValueError('seed mismatch')
    history=[]
    best=initial
    for i in (1,2):
        failed=[t for t in tasks if grade(best['tasks'][t])[0]<n]
        if not failed:break
        attempt=work/str(i)
        shutil.copytree(winner,attempt)
        for t in failed:
            rows=[{k:v for k,v in r.items() if k not in ('seed','error') and type(v) in (int,float,bool)} for r in best['tasks'][t]['runs']]
            context={'find_particles':'Maximize particle F1 >= .60. Count too low with high precision for large round particles suggests increasing round scale toward 1.0 and lowering contrast threshold. Preserve needle scale unless evidence. Diameter is measured times scale, selected by size range.',
            'raster_count':'Count error <=15%. Lower threshold for undercount, reverse for overcount.',
            'tem_autofocus':'Absolute residual under 50 nm. Improve contrast SNR.',
            'center_c2_aperture':'Residual under .01. Reduce retry magnification for clipped discs.',
            'eucentric_height':'Residual under .5 micrometers. Smaller tilt for excessive displacements.'}[t]
            prompt=f'Offline TEM simulator. {t}. {context} Twin results {rows}. Original settings and allowed min/max {KNOBS[t]}. Earlier proposals and scores {history}. Return ONLY JSON array of numbers in listed order. No code.'
            reply=complete(prompt,800)
            (attempt/(t+'.json')).write_text(json.dumps(reply,indent=2))
            path=attempt/(t+'.py')
            try:path.write_text(modify((folder/path.name).read_text(),t,json.loads(reply['answer'])))
            except (ValueError,TypeError) as ex:
                (attempt/(t+'.failure')).write_text(str(ex))
        result=trial(attempt,work/f'trial{i}.log',first,n,tasks)
        keep=improves(best,result)
        history.append(dict(settings={t:json.loads((attempt/(t+'.json')).read_text())['answer'][:150] for t in failed},scores={t:grade(v) for t,v in result['tasks'].items()},accepted=keep))
        if keep:
            best=result
            for p in attempt.glob('*.py'):shutil.copy(p,winner)
        (work/'history.json').write_text(json.dumps(history,indent=2))
    (work/'best.json').write_text(json.dumps(best,indent=2))
if __name__=='__main__':
    work=Path(tempfile.mkdtemp(dir='experiments',prefix='repair-'))/'run'
    print(work,flush=True)
    optimize(ROOT/'merged',work,1,3,['tem_autofocus','eucentric_height','center_c2_aperture','find_particles','raster_count'])
