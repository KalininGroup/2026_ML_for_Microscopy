"""Retrospective check for repeated commanded offsets. No frames read or predictions changed."""
import os,sys,zipfile,io,csv,collections,json,statistics,math
from pathlib import Path
src=Path(sys.argv[1])
folder=Path(__file__).parent
rows=list(csv.DictReader((folder/'pairs.csv').open()))
evidence={(r['series'],r['setting']):r for r in rows}
assert len(evidence)==len(rows)
def group(idx):
    with zipfile.ZipFile(src/f'deepfocus_dataset_{idx}.zip')as z:
        a=collections.defaultdict(list)
        for key in z.namelist():
            if not key.endswith('_summary.csv'):continue
            series='/'.join(key.split('/')[-3:-1])
            for r in csv.DictReader(io.TextIOWrapper(z.open(key))):
                if not r['fname'].endswith('_base.png'):continue
                q=tuple(round(x,5)for x in ((float(r['target_wd'])-float(r['wd']))*1e6,
                       float(r['target_astigx'])-float(r['astigmx']),float(r['target_astigy'])-float(r['astigmy'])))
                a[q].append((series,r['fname'][:-9]))
        return dict(a)
tables=list(map(group,range(3)))
overlap={f'{a},{b}':len(set(tables[a])&set(tables[b]))for a,b in [(0,1),(0,2),(1,2)]}
brackets=[{k:v for k,v in m.items()if abs(k[0])<5}for m in tables]
details=[]
for t,records in sorted(brackets[2].items()):
    rr=[evidence[x]for x in records]
    assert all(abs(float(p['truth_x'])-t[1]/math.hypot(*t[1:]))<1e-4 for p in rr)
    details.append(dict(offset=t,n=len(rr),hits=[int(p['sign_hits'])for p in rr],mean_cosine=statistics.fmean(float(p['cosine'])for p in rr)))
assert sum(x['n']for x in details)==len(rows)
total=dict(base_unique=list(map(len,tables)),bracket_unique=list(map(len,brackets)),overlap=overlap,
    equal_offset_cosine=statistics.fmean(x['mean_cosine']for x in details),
    signs_per_offset=sum(statistics.fmean(x['hits'])for x in details),
    both_correct_all_repeats=sum(min(x['hits'])==2 for x in details),details=details)
print(json.dumps(total,indent=2))

