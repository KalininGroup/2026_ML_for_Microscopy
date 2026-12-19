"""Check a saved L3 result against the independent final server info record. Never contact an instrument."""
import argparse,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from offline.records import need,read_json,finite
from offline.score import prior_sigma

def public():
    folder=ROOT/'legacy'/'level324'
    return read_json(folder/'public_parameters.json'),read_json(folder/'public_nominal.json')

def audit(output,info,status,team,seed):
    need(type(status) is int and status==0,'Nonzero or unknown exit. Any surviving file is unvalidated.')
    need(type(output) is dict and type(info) is dict,'Use two JSON objects.')
    need(type(seed) is int and seed>=0,'Missing expected seed.')
    need(type(team) is str and bool(team.strip()) and output.get('team')==team,'Team name mismatch.')
    for d in (output,info):
        need(d.get('level')=='L3','Level mismatch.')
        need(type(d.get('seed')) is int and d['seed']==seed,'Seed mismatch.')
    for n in (output.get('images'),info.get('acquisitions')):
        need(type(n) is int and n==102,'Incomplete or unexpected image count.')
    for charge in (output.get('acquisitions'),info.get('budget_used')):
        need(finite(charge) and charge==51,'Expected 51 billed units on both independent records.')
    budget=info.get('budget');limit=info.get('time_limit_s')
    need(budget is None or finite(budget) and budget>=51,'Budget or charge mismatch.')
    need(limit is None or finite(limit) and limit>0,'Invalid time limit.')
    cap=min(5400,5400 if limit is None else limit)
    elapsed=info.get('elapsed_s');seconds=output.get('seconds')
    need(finite(seconds) and 0<=seconds<=cap,'Invalid or excessive solver time.')
    need(finite(elapsed) and 0<=elapsed<=cap,'Invalid, late or absent final server time.')
    # Client and service clocks round to .01 and .1 seconds. A post-run record
    # must not clearly predate the client result. Late receipts cannot prove timeliness.
    need(elapsed+.1>=seconds,'Final server record appears older than the result.')
    keys,nom=public()
    est=output.get('estimates')
    need(type(est) is dict and set(est)==set(keys),'Wrong set of optical elements.')
    labels={}; prior=True
    for element,props in keys.items():
        row=est[element]
        need(type(row) is dict and sorted(row)==props,'Property set does not match L3.')
        for prop in props:
            pair=row[prop]
            need(type(pair) is list and len(pair)==2 and all(map(finite,pair)) and pair[1]>0,
                 'Every estimate requires a finite center and positive one-SD width.')
            v,s=pair
            scale=prior_sigma(prop,nom[element])
            prior=prior and v==nom[element].get(prop,0.) and s==scale
            ratio=s/scale
            labels[element+'.'+prop]='well' if ratio<.1 else 'coarse' if ratio<.5 else 'not'
    need(len(labels)==52 and labels==output.get('identifiability'),'Missing or inconsistent identifiability classes.')
    need(not prior,'Output matches the all-prior checkpoint. Fitted output is unconfirmed.')
    return dict(status='structural_checks_passed',parameters=len(labels),images=102,billed_units=51,
                classes={x:list(labels.values()).count(x) for x in ('well','coarse','not')},
                warning='Check exit capture, provenance, fallback messages and run history independently. No accuracy or physical authorization.')
def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('output',type=Path)
    p.add_argument('info',type=Path)
    p.add_argument('--exit-status',type=int,required=True)
    p.add_argument('--team',required=True)
    p.add_argument('--seed',type=int,required=True)
    a=p.parse_args()
    need(a.exit_status==0,'Nonzero exit. Any surviving file is unvalidated.')
    need(a.output.resolve()!=a.info.resolve(),'Require a separate server record.')
    result=audit(read_json(a.output),read_json(a.info),a.exit_status,a.team,a.seed)
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':
    try:main()
    except (ValueError,ArithmeticError,TypeError,KeyError,RecursionError,OSError) as exc:
        print('Unverified.',str(exc),file=sys.stderr);sys.exit(2)
