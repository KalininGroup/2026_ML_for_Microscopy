"""One official practice-score call per already-frozen candidate, aggregates only.

No oracle, truth, or scorer Python function is imported here. Per-parameter CLI
rows are discarded without being exposed to fitting code or saved logs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

def main():
    p=argparse.ArgumentParser();p.add_argument('--edmore-root',required=True);p.add_argument('--wrapper-root');p.add_argument('--run-dir',required=True);a=p.parse_args()
    run=Path(a.run_dir);freeze=json.loads((run/'freeze.json').read_text());output=run/'official-aggregate-evaluation.json'
    if not 0<=int(freeze['job_label'])<1000:
        raise ValueError('This helper evaluates public practice jobs only; secret runs belong to the organizers')
    if output.exists() or (run/'evaluation-started.json').exists():raise RuntimeError('Refusing a second score evaluation')
    for r in freeze['fits']:
        path=run/r['submission'];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    # Persist intent before scoring. A crash/uncertain result is never silently retried.
    (run/'evaluation-started.json').write_text(json.dumps(dict(freeze_sha256=hashlib.sha256((run/'freeze.json').read_bytes()).hexdigest(),
        time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),indent=2)+'\n')
    env=os.environ.copy();env['PYTHONPATH']=str(Path(a.edmore_root)/'vendor/talos-twin')
    if a.wrapper_root:
        env['PYTHONPATH']=str(Path(a.wrapper_root))+os.pathsep+env['PYTHONPATH'];env['EDMORE']=str(Path(a.edmore_root))
    results=[]
    for r in freeze['fits']:
        cmd=[sys.executable,'-m','mlm3.column_oracle.score' if a.wrapper_root else 'tem_twin3.column_oracle.score',str(run/r['submission'])]
        start=time.perf_counter();process=subprocess.run(cmd,env=env,text=True,capture_output=True)
        aggregate=next((line for line in process.stdout.splitlines() if line.startswith('score ')),None)
        # Do not save stdout rows or exception details that might expose internals.
        match=re.fullmatch(r'score ([\d.]+)  \(accuracy ([\d.]+), interval ([\d.]+)\)',aggregate or '')
        record=dict(variant=r['variant'],exit_code=process.returncode,elapsed_s=time.perf_counter()-start,
            aggregate=aggregate,submission_sha256=r['sha256'],per_parameter_output_discarded=True)
        if match:record.update(total=float(match[1]),accuracy=float(match[2]),interval=float(match[3]))
        elif process.returncode or not aggregate:record['status']='failed or unrecognized aggregate; no retry'
        results.append(record)
        output.write_text(json.dumps(dict(seed_label=freeze['job_label'],acquisitions=freeze['acquisitions'],
            results=results,used_for_fit=False,scope='public local practice only'),indent=2)+'\n')
        print(json.dumps(record),flush=True)

if __name__=='__main__':main()
