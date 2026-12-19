"""Descriptive check added after scoring. It does not choose or alter a rule."""
from collections import defaultdict
from pathlib import Path
import csv, json
from statistics import mean
folder=Path(__file__).parent.resolve()
with (folder/'results/cells.csv').open(encoding='utf8',newline='')as f:
    rows=[r for r in csv.DictReader(f)if int(r['exact'])]
key=lambda r:(r['image'],r['cell'])
common={key(r)for r in rows if r['tag']=='unet'}&{key(r)for r in rows if r['tag']=='starter'}
def counts(data,t):
    lost=[r for r in data if float(r['raw_err'])<=t<float(r['smooth_err'])]
    gained=[r for r in data if float(r['smooth_err'])<=t<float(r['raw_err'])]
    return dict(n=len(data),lost=len(lost),gained=len(gained),
          stable_loss=sum(not int(r['switch_within'])for r in lost),
          lost_with_switch=sum(int(r['strict_switch'])for r in lost),
          switch_pass_both=sum(int(r['strict_switch'])and max(float(r['raw_err']),float(r['smooth_err']))<=t for r in data))
report={}
for tag in ['unet','starter']:
    pool=[r for r in rows if r['tag']==tag]
    for scope,selected in [('all',pool),('both',[r for r in pool if key(r)in common]),('fine',[r for r in pool if r['image']!='sm_7_0'])]:
        for tolerance in (5,10,20):
            groups=defaultdict(list)
            for r in selected:groups[r['group']].append(r)
            subs={g:counts(d,tolerance) for g,d in groups.items()}
            changes=[100*(v['gained']-v['lost'])/v['n']for v in subs.values()]
            entry=dict(counts=counts(selected,tolerance),by_group=subs,change_pp=mean(changes))
            report[f'{tag}_{scope}_{tolerance}']=entry
            if tolerance==10:print(tag,scope,entry['counts'],round(entry['change_pp'],3))
if __name__=='__main__':
    dst=folder/'Transitions.json'
    if dst.exists():assert json.loads(dst.read_bytes())==report
    else:dst.write_bytes(json.dumps(report,indent=2).encode())
