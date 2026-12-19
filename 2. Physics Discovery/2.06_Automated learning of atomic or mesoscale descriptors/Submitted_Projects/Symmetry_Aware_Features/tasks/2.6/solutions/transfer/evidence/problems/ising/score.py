import json,os
from pathlib import Path
from instances import roster

def check(payload):
    stage,groups=payload
    expected=roster(stage)
    if set(expected)!=set(groups):raise ValueError('incomplete roster')
    instances={}
    score=0
    for key,n in expected.items():
        p=groups[key]
        truth=''.join(str(i)*60 for i in range(n))
        if type(p)!=list or len(p)!=10 or any(type(v)!=str or len(v)!=len(truth)
            or set(v)-set(truth) for v in p):raise ValueError('invalid predictions')
        err=sum(a!=b for a,b in zip(p[0],truth))
        instances[key]=err
        instances[key+'/changes']=sum(a!=b for row in p[1:] for a,b in zip(row,p[0]))
        if not key.endswith('/cv'):score+=err
    return dict(score=score,instances=instances)

if __name__=='__main__':
    result=check(json.loads(Path('output.json').read_text()))
    Path(os.environ["HILLCLIMB_RESULT"]).write_text(json.dumps(result))
