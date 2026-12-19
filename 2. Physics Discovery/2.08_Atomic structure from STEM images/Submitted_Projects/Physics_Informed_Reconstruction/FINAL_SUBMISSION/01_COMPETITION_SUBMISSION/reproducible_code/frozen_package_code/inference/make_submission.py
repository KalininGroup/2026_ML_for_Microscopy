"""Build the submission ZIP (one CSV, columns id,prediction; prediction = escaped POSCAR) from a predictions JSONL
or an infer_2209.py output directory, using the frozen Final_Submission packaging/validator (submission_tools.py).
usage: python make_submission.py PREDICTIONS(.jsonl|dir) IDS.json OUT.csv.zip   (IDS.json: list of official ids)"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from submission_tools import package
def load(p):
    p=Path(p);recs=[json.loads(f.read_text()) for f in sorted(p.glob('*.json'))] if p.is_dir() else [json.loads(l) for l in open(p)]
    out={}
    for r in recs:
        if r.get('status','ok')!='ok':continue
        g=lambda k:json.loads(r[k].replace("'",'"')) if isinstance(r[k],str) else r[k]
        out[r['id']]=dict(lattice=g('lattice'),frac=[[x%1 for x in v] for v in g('frac')],elements=g('elements'))
    return out
if __name__=='__main__':
    rows=load(sys.argv[1]);ids=json.load(open(sys.argv[2]));out=Path(sys.argv[3]).resolve()
    package(rows,ids,out);print('wrote',out,len(ids))
