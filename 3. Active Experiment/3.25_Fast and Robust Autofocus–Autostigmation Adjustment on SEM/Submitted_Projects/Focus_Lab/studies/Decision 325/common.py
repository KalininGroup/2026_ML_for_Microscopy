from pathlib import Path
import numpy as np,sys,json,os,csv,gzip,hashlib
from collections import Counter
D=Path(__file__).resolve().parent
P=Path(os.environ['PACK325'])
sys.path.insert(0,str(P/'code'))
from signals import read,VOLS,DATES
from learn import groups,load
from episodes import cases
from replay import Exit,encode,decode
from focus_first import tune_focus
from experiment import subset,STRESS
MATS=json.loads((P/'code/align.json').read_text())
def proof(filename):return hashlib.sha256(Path(filename).read_bytes()).hexdigest()
def compare(start,h,frame,net,cap,rule,mat,controller=tune_focus):
    """Controller has access exclusively to its own history, credit and input observations."""
    pos=start;ext=0;path=[];info=Counter()
    def buy(d):
        nonlocal pos,ext
        assert len(path)<cap-1 and sum(j!=0 for j in d)==1 and max(map(abs,d))<=2
        path.append(d)
        pos=tuple(i+j for i,j in zip(pos,d))
        if h is not None:
            if max(map(abs,pos))>h+2:raise Exit()
            if max(map(abs,pos))>h:ext+=1
        return frame(pos,len(path))
    try:
        controller(frame(start,0),buy,cap,rule,net,mat,None,info)
        out='success'if pos==(0,0,0)else 'wrong_stop'
    except Exit:out='left_area'
    return [out,len(path)+1,ext,sum(map(abs,pos)),encode(path)]
def ref(v,split='date',cap=25,arm='agreement',seed=325):
    with gzip.open(P/'results/focus/clean'/(v+'.csv.gz'),'rt')as f:
        return {tuple(int(r[c])for c in 'zxy'):[r['outcome'],int(r['requests']),int(r['synthetic']),int(r['error']),r['path']]for r in csv.DictReader(f)if r['rule']==arm and int(r['cap'])==cap and r['split']==split and int(r['seed'])==seed}

