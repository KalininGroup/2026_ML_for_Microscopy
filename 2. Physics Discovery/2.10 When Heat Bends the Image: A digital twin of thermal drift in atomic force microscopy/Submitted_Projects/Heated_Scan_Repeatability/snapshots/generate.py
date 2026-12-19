"""Compile the static stored-report viewer. This script does not evaluate any controller."""
from pathlib import Path as P
import sys,csv,json
ROOT=P(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from snapshot20 import epochs
from math import isclose
dataset={}
methods=['pooled','anchor_four','anchor_SE+NE','anchor_NE','eight_SE+NE','old_pair','command']
for tag in ('regular1','regular3','shift1','shift3'):
    study=ROOT/'study';group=study/tag
    profiles=[json.loads(t)for t in (study/('regular-inputs.jsonl'if tag.startswith('reg')else'shift-inputs.jsonl')).read_text().splitlines()]
    def csvrows(name):
        with (group/name).open()as f:return list(csv.DictReader(f))
    totals={r['name']:r for r in csvrows('outcomes.csv')}
    values=[]
    for raw,w,bill in zip(profiles,csvrows('wait.csv'),csvrows('counts.csv'),strict=True):
        assert int(w['i'])==raw['i']==int(bill['i'])
        p=raw['profile'];h=int(p[-1][0]);t=epochs(p,'anchor').tolist();eight=epochs(p,'eight').tolist()
        waits=[int(w[m])for m in methods];counts=[int(bill[m])for m in methods]
        assert counts[2]==2*(1+sum(x<=h+waits[2]for x in t))and len(eight)==8
        assert counts[0]==4*(h+1+waits[0])
        values.append([p,t,eight,waits,counts])
    for i,name in enumerate(methods):
        row=totals[name]
        assert isclose(float(row['mean_values']),sum(x[4][i]for x in values)/len(values))
        assert isclose(float(row['mean_wait']),sum(x[3][i]for x in values)/len(values))
    dataset[tag]=dict(records=values,methods=[totals[n]for n in methods])
page=(ROOT/'overview.template.txt').read_text()
(ROOT/'index.html').write_text(page.replace('%%RECORDS%%',json.dumps(dataset,separators=(',',':'))))
