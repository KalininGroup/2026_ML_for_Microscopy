"""Descriptive stress checks. Keep every seed in the main report."""
import csv,statistics,collections
from pathlib import Path
root=Path(__file__).parent
def read(p):
    with (root/p).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
fits={(int(a['fold']),int(a['seed'])):a for a in read('analysis/earlier/training.csv')if a['split']=='date'and a['mode']=='full'}
assert len(fits)==21 and sum(a['warning']=='True' for a in fits.values())==9
results=[a for a in read('results/focus/clean_detail.csv')if a['split']=='date'and a['cap']=='25']
dates=sorted({a['date']for a in results})
def table(name,keep):
    out=[]
    for rule in ('combined','jump2','agreement'):
        groups=collections.defaultdict(list)
        for a in results:
            if a['rule']==rule and keep(a):groups[a['volume']].append(float(a['exact']))
        assert len(groups)==40
        out.append(statistics.fmean(statistics.fmean(x)for x in groups.values()))
    print(name, *(round(x*100,4)for x in out),round(100*(out[-1]-out[0]),4))
print('Subset     combined jump2 agreement gain_over_combined_pp')
table('all',lambda a:True)
for seed in ['325','326','327']:table(seed,lambda a:a['seed']==seed)
for flag in ('False','True'):
    table('warning='+flag,lambda a:fits[5+dates.index(a['date']),int(a['seed'])]['warning']==flag)
def date_gain(date):
    avg=lambda k:statistics.fmean(float(a['exact'])for a in results if a['date']==date and a['rule']==k)
    return avg('agreement')-avg('combined')
print('Giving each date equal weight, agreement minus combined in points',100*statistics.fmean(map(date_gain,dates)))

