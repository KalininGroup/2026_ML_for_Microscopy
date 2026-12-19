from pathlib import Path
import collections,os,csv,zipfile,io,itertools,json,hashlib
import metadata
D=Path(__file__).parent
def support(i):
    f=Path(os.environ['EX_DATA'])/f'deepfocus_dataset_{i}.zip'
    md5=['b203da30ffe73b37e237b0588e54b89e','b4e621a0a66057e1f575206db29ed6fa','1bf7b423580a1474239ab76a7d50e969']
    with f.open('rb') as raw:assert hashlib.file_digest(raw,'md5').hexdigest()==md5[i]
    out=[]
    with zipfile.ZipFile(f)as z:
        records=set(z.namelist())
        for k in sorted(x for x in records if x.endswith('_summary.csv')):
            folder=k.rsplit('/',1)[0]
            info=list(csv.DictReader(io.TextIOWrapper(z.open(k),encoding='utf-8-sig')))
            files=collections.Counter(r['fname']for r in info)
            points=set();labelled=set()
            for r in info:
                name=r['fname']
                if files[name]>1:
                    assert name.endswith('_focused_after.png')
                    continue
                assert folder+'/'+name in records
                pt=tuple(float(r[c])for c in ['wd','astigmx','astigmy'])
                points.add(pt)
                if name.endswith('_base.png'):labelled.add(pt)
            def transitions(x):
                counts=[collections.Counter(tuple(coord for j,coord in enumerate(p)if j!=d)for p in x)for d in range(3)]
                return [max(y.values()) for y in counts]
            r=transitions(points)
            r2=transitions({(round(p[0]*1e6,3),round(p[1],5),round(p[2],5)) for p in points})
            out.append(dict(archive=i,series=folder,settings=len(labelled),frames=len(points),repeated_names=sum(x>1 for x in files.values()),wd=r[0],x=r[1],y=r[2],rounded_wd=r2[0],rounded_x=r2[1],rounded_y=r2[2]))
    return out
if __name__=='__main__':
    data=[]
    for i in [0,1,2]:
        rows=support(i);data+=rows
        print(i,len(rows),sum(r['settings']for r in rows),sum(r['frames']for r in rows),{c:max(r[c]for r in rows)for c in ('wd','x','y','rounded_x','rounded_y')})
    with (D/'grid_coverage.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    with metadata.archive()as z:
        lookup=metadata.lookup(z)
        indexes=[]
        for i in range(1,51):
            t=[metadata.tags(z.read(lookup[g,i]))for g in ('Noisy','Clean','low','high')]
            for j in (0,2):
                assert all(t[j][k]==t[j+1][k]for k in ('WD','StigmatorX','StigmatorY','StageX','StageY'))
            indexes.append([i,len({(r['StageX'],r['StageY'])for r in t}),len({(r['WD'],r['StigmatorX'],r['StigmatorY'])for r in t})])
        print('per ID distinct stage pairs, optical states',collections.Counter(tuple(x[1:]) for x in indexes))

