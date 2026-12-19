"""An offline, self-contained view of the primary contrast with paired detector inputs."""
import base64,gzip,csv,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paths325 import *
from audit import check
def encode(im):
    ok,blob=cv2.imencode('.png',im)
    assert ok and np.array_equal(cv2.imdecode(blob,0),im)
    return 'data:image/png;base64,'+base64.b64encode(blob).decode()
def readz(path):
    with gzip.open(path,'rt',newline='')as f:return list(csv.DictReader(f))
def samples(pairs):
    out=[]
    for d in days:
        dd=[a for a in pairs if a['date']==d]
        for direction,name in [(-1,'Smaller error'),(0,'Equal error'),(1,'Larger error')]:
            group=[a for a in dd if int(np.sign(int(a['delta'])))==direction]
            if not group:continue
            # Fixed central index of lexicographically ordered volume and start IDs, never selected by appearance.
            u=sorted(group,key=lambda a:(a['volume'],int(a['index'])))[len(group)//2]
            v=u['volume'];i=int(u['index'])
            h=width(v)//2
            q=tuple(int(u[k])for k in 'zxy')
            t=(h if q[0]>0 else -h,*q[1:])
            g=synth.GridImages(raw,v)
            f=synth.GridFit.from_npz(inputs/v/'inner.npz')
            assert f.exclude_outer
            a=g.image(t)
            b,_=synth.GridSynth(g,f,f).heldout_frame(t,draw=0)
            meta=csvin(inputs/v/'rendered.csv')[i*5]
            assert meta['real_sha']==hashed(a) and meta['sim_sha']==hashed(b)
            jumps=readz(results/(v+'-first.csv.gz'))
            runs=readz(results/(v+'-episodes.csv.gz'))
            commands=[];stops=[]
            for branch in (-1,0):
                r=next(r for r in jumps if int(r['index'])==i and int(r['draw'])==branch)
                commands.append([int(r[k])for k in ('jz','jx','jy','error')])
                for arm in ('multiH','hybrid'):
                    e=next(e for e in runs if int(e['index'])==i and int(e['draw'])==branch and e['arm']==arm)
                    stops.append([int(e['hit']),int(e['cost']),e['stop']])
            out.append(dict(date=d,volume=v,index=i,group=name,count=len(group),q=q,probe=t,real=encode(a),sim=encode(b),cmd=commands,stop=stops))
    return out
def main():
    check()
    def get(f):return csvin(results/(f+'.csv'))
    dates=[r for r in get('date')if r['pair']=='draw0']
    values=[r for r in get('overall') if r['weight']=='equal_date']
    data={'dates':dates,'draws':values,'gate':json.loads((results/'decision.json').read_bytes()),'counts':get('sums')[0],
        'examples':samples(get('primary_pairs'))}
    template=(wd/'probe-view.html.in').read_text(encoding="utf-8")
    page=template.replace('/*DATA*/',json.dumps(data,separators=(',',':'),ensure_ascii=True))
    (wd/'Inspect.html').write_text(page,encoding='utf-8')
    print(len(data['examples']),'examples,',len(page),'bytes before UTF-8 conversion')
if __name__=='__main__':main()

