"""Generate, check and compare bounded numerical autofocus algorithms on development seeds."""
import os,subprocess,sys,json,statistics,tempfile,shutil
from pathlib import Path
from request_focus import generate
def evaluate(folder,log,first,n):
    with log.open('x') as f:
        subprocess.run(['bash','team.sh','--tasks','tem_autofocus','--first-seed',str(first),'--seeds',str(n)],env={**os.environ,'SKILL_DIR':str(folder)},stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180+n*50)
    result=Path(log.read_text().splitlines()[0])/'skills/result.json'
    return json.loads(result.read_text())
def measure(d):
    task=d['tasks']['tem_autofocus'];runs=task['runs']
    return dict(passed=sum(r['ok'] and not r['error'] for r in runs),trials=len(runs),mean_s=task['mean_seconds'],score=task['score'],worst_nm=max(abs(r['defocus_nm']) for r in runs),frames=d['acquisitions']['tem_autofocus'])
def experiment(root,start=1,limit=4,first=21,n=5):
    if first<1 or n<1 or first+n>61 or limit>6: raise ValueError('Invalid development settings')
    baseline=root/'baseline.log'
    if not baseline.exists():base=evaluate('parallax/experiments/machine_1/fcdd85a6d224a877/generated_skills',baseline,first,n)
    else:base=json.loads((Path(baseline.read_text().splitlines()[0])/'skills/result.json').read_text())
    assert [r['seed'] for r in base['tasks']['tem_autofocus']['runs']]==list(range(first,first+n))
    (root/'baseline.json').write_text(json.dumps(base,indent=2))
    ref=measure(base); print('Reference',ref,flush=True)
    feedback=''
    for i in range(start,start+limit):
        folder=root/f'attempt-{i}'
        if folder.exists(): code=(folder/'proposal.txt').read_text()
        else:code=generate(folder,feedback)
        chk=subprocess.run([sys.executable,'planner_check.py',str(folder)],text=True,capture_output=True,timeout=12)
        if chk.returncode:
            reason=(chk.stderr.strip().splitlines() or ['Planner timeout'])[-1][:400]
            (folder/'rejected.txt').write_text(reason)
            print(i,reason,flush=True)
        else:
            result=evaluate(folder,folder/'trial.log',first,n)
            (folder/'result.json').write_text(json.dumps(result,indent=2))
            m=measure(result)
            print(i,m,flush=True)
            accepted=m['passed']==n and max(m['frames'])<=17 and m['score']>ref['score'] and m['worst_nm']<40
            decision=dict(reference=ref,candidate=m,advance_to_validation=accepted,attempt=i)
            (folder/'decision.json').write_text(json.dumps(decision,indent=2))
            if accepted:
                (root/'export').mkdir(exist_ok=True)
                shutil.copy2(folder/'tem_autofocus.py',root/'export/tem_autofocus.py')
                return
            reason='Improve speed or accuracy. '+str(m)+' target '+str(ref)+' residuals nm '+str([round(r['defocus_nm'],1) for r in result['tasks']['tem_autofocus']['runs']])
        feedback='\nPrevious failure: '+reason+"""
Write a fresh compact function. Freeze coarse winner via range(7) ONLY. Use offsets [-300,300,-600,600] then choose winner via range(11) ONLY. Use offsets [-80,80,-160,160]. Use best of all 15 at end. No duplicate checks needed with fixed centers. For interpolation only use equally spaced neighbors at +/-80 nm, delta=40*(leftY-rightY)/(leftY-2*bestY+rightY), otherwise use best sample directly. Keep it compact, under 40 lines. No nested functions. Previous code:\n"""+code[:4200]
if __name__=='__main__':
    exp=Path(tempfile.mkdtemp(prefix='adaptive-',dir='experiments'))
    print(exp,flush=True)
    experiment(exp)
