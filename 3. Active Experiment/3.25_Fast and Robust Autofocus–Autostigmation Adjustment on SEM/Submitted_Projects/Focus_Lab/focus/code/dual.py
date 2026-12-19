from signals import DATA,VOLS,DATES
import csv
with (DATA/'volumes.csv').open(encoding='utf-8-sig')as f:
    mag={r['volume_id']:int(r['magnification_x'])for r in csv.DictReader(f) if r['magnification_x']}

def cells():
    for k,(date,zoom)in enumerate(sorted(set((DATES[v],mag[v])for v in mag))):
        train=[v for v in VOLS if v in mag and mag[v]!=zoom and DATES[v]!=date]
        val=[v for v in VOLS if v in mag and mag[v]==zoom and DATES[v]==date]
        assert len(train)>0 and len(val)>0 and not set(train)&set(val)
        yield dict(fold=k,date=date,zoom=zoom,train=train,val=val)
