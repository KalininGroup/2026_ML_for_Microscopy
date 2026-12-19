"""Rebuild the viewer from its source, archived results and embedded image cache."""
from pathlib import Path
import json,csv,hashlib,sys,argparse,base64,statistics
HERE=Path(__file__).resolve().parent
SRC=HERE/'src'
APP=HERE/'Focus-Lab.html'
ROOT=HERE.parent
A=ROOT/'studies'/'Robustness 325'
R=ROOT/'studies'/'Reliability 325'
P=ROOT/'studies'/'Paper visibility 325'
def readrows(path):
    def val(t):
        if not t:return None
        try:return int(t)
        except ValueError:
            try:return float(t)
            except ValueError:return t
    with path.open(encoding='utf-8-sig',newline='')as f:
        return [{k or 'group':val(v)for k,v in row.items()}for row in csv.DictReader(f)]
def merge(volume):
    def index(r):return r['split'],r['cap'],r['arm'],r.get('v',r.get('volume'))
    rows={index(r):r for r in readrows(R/('by_volume.csv' if volume else 'summary.csv'))}
    for r in readrows(A/('stop_volumes.csv' if volume else 'stop.csv')):
        assert index(r)in rows
        rows[index(r)]=r
    return [dict(split=s,cap=c,arm=a,v=v,**{k:r[k]for k in 'date exact strict requests exit travel seen timeout issued'.split() if k in r})for (s,c,a,v),r in rows.items()]
def refresh(info):
    info.update(bench=merge(False),vol=merge(True))
    for k,name in dict(graft='equal_summary',gv='graft_by_volume',stay='graft_control_summary',abl='ablation_summary',pilots='screen_summary',refit='refit_summary').items():
        info[k]=readrows(A/(name+'.csv'))
    for k in ['sim','paired']:info[k]=readrows(R/(k+'_summary.csv'))
    for k,n in dict(groups='paired',joint='joint',landscape='landscape',peaks='duration_peaks').items():info[k]=readrows(A/(n+'.csv'))
    rows=[r for r in readrows(P/'poses.csv') if r['source']=='clean' and r['window']=='full' and r['x']==r['y']==0]
    info['sweep']=[[[r['low']for r in sorted(rows,key=lambda a:a['z'])if r['site']==i and r['flat']==f]for f in [0,1]]for i in range(10)]
    assert all(len(line)==11 for site in info['sweep']for line in site)
    return json.dumps(info,separators=(',',':'),allow_nan=False)
def extract(raw,name):
    tag='<script type="application/json" id="'+name+'">'
    start=raw.index(tag)+len(tag)
    return raw[start:raw.index('</script>',start)]
def check(info,poses,images):
    assert len(poses)==25346 and len(images)==541
    limits={}
    for key in poses:
        v,p=key.split('/')
        limits[v]=max(limits.get(v,0),max(abs(int(x)) for x in p.split(',')))
    for key,entry in poses.items():
        if key.startswith('10/'):
            assert hashlib.sha256(base64.b64decode(images[key])).hexdigest()==entry[1]
        for cap,(path,ok,strict,exit,travel)in entry[4].items():
            v,pos=key.split('/')
            p=tuple(map(int,pos.split(',')))
            h=limits[v]
            distance=0;ext=False
            for b in bytes.fromhex(path):
                d=(b//25-2,b//5%5-2,b%5-2)
                assert sum(n!=0 for n in d)==1 and max(map(abs,d))<=2
                p=tuple(a+t for a,t in zip(p,d))
                distance+=sum(map(abs,d))
                ext|=max(map(abs,p))>h
            assert len(path)//2+1<=int(cap)
            assert (distance,not any(p),not any(p)and not ext,max(map(abs,p))>h+2)==(travel,ok,strict,exit)
    paths=info['cases']+[p for group in info['pairs'].values()for p in (group['ppo'],*group['variants'].values())]
    assert len(paths)==26
    for c in paths:
        for i,f in enumerate(c['frames']):
            assert f['key']in images and f['ext']==(f['key']not in poses)
            if i:assert f['p']==[a+b for a,b in zip(c['frames'][i-1]['p'],f['d'])]
            if not f['ext']:
                assert abs(poses[f['key']][2]-f['weak'])<.00002
                assert abs(poses[f['key']][3]-f['total'])<.00002
        assert int(not any(f['p']))==c['exact']
        assert int(c['exact']and not any(f['ext']for f in c['frames']))==c['strict']
    for r in info['bench']:
        rows=[t for t in info['vol'] if all(t[k]==r[k]for k in ['cap','split','arm'])]
        assert len(rows)==len(set(t['v']for t in rows))==(33 if r['split']=='dual'else 40)
        for k in ['exact','strict','requests','travel','exit','seen']:
            if k in r:assert abs(statistics.mean(t[k]for t in rows)-r[k])<1e-8,(k,r)
    for r in info['graft']:
        rows=[t for t in info['gv']if (r['cap'],r['reserve'])==(t['cap'],t['reserve'])]
        assert len(rows)==40
        for k in ['base','MS','base_strict','MS_strict','equal_cost','cost','base_cost','wins','losses']:
            assert abs(statistics.mean(t[k]for t in rows)-r[k])<1e-8
    print(len(paths),'paths,',len(info['bench']),'benchmark rows,',len(info['vol']),'volume rows and 6 return comparisons checked')
def build(out=None):
    if not __debug__:raise SystemExit('Run with assertions enabled')
    raw=APP.read_text(encoding='utf8')
    data=extract(raw,'dataset')
    poses=extract(raw,'poses')
    media=extract(raw,'images')
    info=json.loads(data)
    updated=refresh(info)
    assert updated==data,'Benchmark values differ from frozen viewer'
    del raw
    check(info,json.loads(poses),json.loads(media))
    text=lambda n:(SRC/n).read_text(encoding='utf8')
    content=text('layout.html').replace('/*STYLE*/',text('style.css')).replace('/*APP*/','\n'.join(text(n+'.js')for n in ['core','replay','manual','trips','bench','stress','context','main']))
    for k,v in [('DATA',updated),('POSES',poses),('IMAGES',media)]:
        assert '<' not in v and content.count('@@'+k+'@@')==1
        content=content.replace('@@'+k+'@@',v)
    buf=content.encode('utf8')
    if out:
        with out.open('xb')as handle:handle.write(buf)
    else:assert buf==APP.read_bytes(),'Rebuild differs from frozen HTML'
    print('SHA-256',hashlib.sha256(buf).hexdigest())
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,help='Write to a new file instead of comparing bytes')
    build(parser.parse_args().out)

