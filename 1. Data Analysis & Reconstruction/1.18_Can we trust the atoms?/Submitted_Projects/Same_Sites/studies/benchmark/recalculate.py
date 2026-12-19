from pathlib import Path
import math,csv,json
rev=Path(__file__).resolve().parent
evid=rev/'evidence'
pack=evid/'atoms'
def table(f):
 with f.open(newline='',encoding='utf-8-sig') as file:return list(csv.DictReader(file))
def data(f):return json.loads(f.read_bytes())
def dump(f,d):
 if f.exists():assert d==data(f)
 else:f.write_text(json.dumps(d,indent=2),encoding='utf8')
from collections import Counter
import statistics
facts={}
devlist=table(evid/'atoms/development/analysis/frames.csv');tes=table(evid/'atoms/results/ladder/frames.csv')
for name,xx,num in [('development',devlist,96),('test',tes,404)]:
 groups=Counter(x['group_id'] for x in xx);assert len(groups)==num and all(k==12 for k in groups.values())
 facts[name]=[num,len(xx)]
assert not set(x['group_id'] for x in devlist)&set(x['group_id'] for x in tes)
facts['disjoint_by_group_id']=True
rr=table(evid/'atoms/results/ladder/draws.csv');assert len(rr)==10000
for field in ('yield_gain_pp','gain_vs_count_gap_pp','gain_vs_nonzero_pp'):
 x=sorted(float(r[field]) for r in rr)
 def percentile(f):
  k=(len(x)-1)*f;l=math.floor(k)
  return x[l]+(x[l+1]-x[l])*(k-l)
 result=[percentile(v) for v in [.025,.5,.975]]
 assert all(abs(q-z)<1e-8 for q,z in zip(result,data(pack/'results/receipt.json')['ladder']['intervals'][field]))
 facts[field]=result
facts['level_wise_pass_if_remove_9_10_11']=sum(float(t['f1'])>=.8 for t in tes if int(t['noise_level'][-2:])<9)
facts['random_expectation_75pct']=.75*sum(float(t['f1'])>=.8 for t in tes)
facts['ranking_changes_vs_gap']=data(rev/'checks/atom_summary.json')['pooled']
z=table(rev/'checks/experimental_flags.csv')
facts['same_experimental_flags']=all(v['flag']==v['unlinked'] and int(v['flag'])==(float(v['nearest'])>2) for v in z)
facts['worst_level_removed_diff']=sum(int(t['agreement'])-int(t['gap']) for t in table(rev/'checks/rankings.csv') if t['stratum'] not in ['pooled','noise-11'])
facts['f1_drop_frames']=sum(float(t['raw_f1'])>float(t['f1']) for t in table(evid/'atoms/results/experimental/frames.csv'))
facts['execution_corrections']='The first exploratory summary writer failed to serialize an int64. A conversion to a Python integer fixed the export, and the same check completed. No frozen scripts or files changed.'
dump(rev/'checks/recalculation.json',facts)
print(facts)
