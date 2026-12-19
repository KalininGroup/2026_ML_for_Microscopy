import sys, subprocess
from inputs import *

def score(out):
    freeze=out/'FREEZE.json'
    with (out/'comparison.log').open('w') as f:
        subprocess.run([sys.executable,orig/'solve/compare_reference.py',freeze,sys.argv[2],out/'reference_comparison.json'],check=True,stdout=f,stderr=subprocess.STDOUT)
    ref=json.loads((out/'reference_comparison.json').read_text())['comparisons']
    rows=list(csv.DictReader((out/'merge_metrics.csv').open()))
    attempts=[]; summary=[]; pairs={}
    for row in rows:
        digest=row['table_sha256']
        ss=[]
        for seed in range(1,17):
            d=Path('models')/digest/f'seed-{seed:02}'
            sol=json.loads((out/d/'solve_summary.json').read_text())
            rec=sol['attempts'][0]
            m=ref.get(str(d/'model_restrained.cif'),{})
            order=('as_labelled','a_c_exchanged')
            setting=max(order,key=lambda k:m.get(k,{}).get('within_0p5',0)) if m else None
            v=m.get(setting,{})
            num=v.get('within_0p5',0)
            s=dict(population=row['population'],method=row['method'],convention=row['convention'],seed=seed,space_group=sol['space_group_used'],solver_reflections=sol['n_reflections'],phase_transition=int(rec['phase_transition']),blind_atoms=rec['matched'],model_emitted=int(bool(m)),reference_setting=(setting if v.get('matched') else ''),reference_matched=v.get('matched',0),reference_within_0p5=num,elements_agree=v.get('elements_agree',0),rms_A=v.get('rms'),max_distance_A=v.get('max'),complete=int(num==13),model_directory=str(d))
            ss.append(s)
            key=(s['population'],s['convention'],seed)
            p=pairs.setdefault(key,dict(population=key[0],convention=key[1],seed=seed))
            p[row['method']+'_complete']=s['complete']
            p[row['method']+'_blind_atoms']=s['blind_atoms']
            p[row['method']+'_reference_atoms_within_0p5']=num
        attempts.extend(ss)
        good=[s for s in ss if s['complete']]
        err=[s['rms_A'] for s in good]
        summary.append(dict(**row,space_group=ss[0]['space_group'],solver_reflections=ss[0]['solver_reflections'],attempts=len(ss),blind_13=sum(s['blind_atoms']==13 for s in ss),reference_complete=len(good),all_elements_correct=sum(s['elements_agree']==13 for s in good),reference_rms_A_median=np.median(err) if err else None,reference_rms_A_min=min(err,default=None),reference_rms_A_max=max(err,default=None),complete_seeds=' '.join(str(s['seed']) for s in good),reference_setting=' '.join(sorted({s['reference_setting'] for s in good}))))
    csvout(out/'comparison.csv',summary)
    csvout(out/'seeds.csv',attempts)
    csvout(out/'paired_seeds.csv',list(pairs.values()))

if __name__=='__main__': score(Path(sys.argv[1]).resolve())
