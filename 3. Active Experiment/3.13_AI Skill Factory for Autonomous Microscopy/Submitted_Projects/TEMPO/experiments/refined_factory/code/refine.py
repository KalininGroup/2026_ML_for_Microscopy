"""Second freeze. Learn two size scales and a multiplicative count bias from development data only."""
from pathlib import Path
from freeze_full import digest
from twin_repair import ROOT,ingest
import os,statistics,subprocess,json,shutil
def read(p):return json.loads(p.read_text())
def fit():
    dev=read(ROOT/'dev.json')['tasks']['raster_count']['runs']
    if [r['seed'] for r in dev]!=[1,2,3]:raise ValueError('expected development measurements')
    ratio=round(statistics.median(r['true']/r['count'] for r in dev),4)
    if not .85<=ratio<=1.15:raise ValueError('unreliable count correction')
    meta={'count_factor':ratio}
    for needle,seeds in [(True,[20,22]),(False,[4,6])]:
        scenes=[read(ROOT/f'sweep-{seed}.json') for seed in seeds]
        assert [s['seed'] for s in scenes]==seeds and all(s['needle']==needle for s in scenes)
        base=.8 if needle else 1.05
        def rank(group):
            values=[r['f1'] for r in group]
            return min(values),sum(values),-abs(group[0]['scale']-base)
        groups=list(zip(*(s['rows'] for s in scenes),strict=True))
        best=max(groups,key=rank)
        assert best[0]['scale']==best[1]['scale']
        ref=next(g for g in groups if g[0]['scale']==base)
        if rank(best)[0]-rank(ref)[0]<.01:best=ref
        meta['needles' if needle else 'round']={'seeds':seeds,'before':ref,'after':best,'scale':best[0]['scale']}
    return meta
def build(folder):
    meta=fit()
    shutil.copytree(ROOT/'frozen',folder)
    p=folder/'find_particles.py'
    src=p.read_text().replace('cd = d * 0.8\n',f"cd = d * ({meta['needles']['scale']} if min_size>=40 else 0.8)\n").replace('1.05 if min_size',f"{meta['round']['scale']} if min_size")
    p.write_text(src)
    p=folder/'raster_count.py'
    p.write_text(p.read_text().replace("return {'count':count(im.data,px,X-x,Y-y)}","""# Median recovery correction fitted on three development fields.
        n=count(im.data,px,X-x,Y-y)
        return {'count':round(n*"""+str(meta['count_factor'])+""")}"""))
    for p in folder.glob('*.py'):compile(p.read_text(),str(p),'exec')
    return meta
def run():
    folder=ROOT/'refined'
    meta=build(folder)
    meta['sha256']=digest(folder)
    (ROOT/'refined.json').write_text(json.dumps(meta,indent=2))
    log=ROOT/'validation-204.log'
    with log.open('x') as f:
        subprocess.run(['bash','run.sh','--first-seed','204','--seeds','3'],env={**os.environ,'SKILL_DIR':str(folder),'TEAM_BENCH':'0'},stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1600)
    result=ingest(folder,log)
    print(result['score'])
if __name__=='__main__':run()
