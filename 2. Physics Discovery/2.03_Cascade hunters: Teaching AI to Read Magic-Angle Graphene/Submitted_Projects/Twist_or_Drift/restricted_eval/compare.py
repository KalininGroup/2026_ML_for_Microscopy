"""Unseal only after a locked forecast. No magnetic-field files are read here."""
from pathlib import Path
import argparse,hashlib,json
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main(a):
    receipt=a.forecast.with_suffix('.sha256')
    assert sha(a.forecast)==receipt.read_text().split()[0]
    forecasts=json.loads(a.forecast.read_text())
    reference=a.source/'experiment/yu2022/meta.json'
    ref=json.loads(reference.read_text())['panels']
    result={}
    for panel,r in forecasts['tests'].items():
        angle=float(ref[panel]['twist_angle_deg'])
        point=r['6K']['point'][0]
        result[panel]=dict(theta=point,reference=angle,error=abs(angle-point),constant=abs(angle-1.05))
        print(panel,result[panel])
    assert len(result)==2
    metrics={k:sum(r[k] for r in result.values())/len(result) for k in ['error','constant']}
    print(metrics)
    text=json.dumps(dict(rows=result,mae=metrics,forecast=sha(a.forecast),metadata=sha(reference)),
         indent=2,sort_keys=True,allow_nan=False)+'\n'
    if a.out.exists():assert a.out.read_text()==text
    else:a.out.write_text(text)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--forecast',required=True,type=Path)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    main(p.parse_args())
