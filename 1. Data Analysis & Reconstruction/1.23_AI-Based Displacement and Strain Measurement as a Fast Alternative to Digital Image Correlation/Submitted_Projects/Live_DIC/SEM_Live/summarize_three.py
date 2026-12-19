"""Summarise the paired study and produce a figure for the write-up."""
from pathlib import Path
import numpy as np
from statistics import median
import csv,math
from PIL import Image,ImageDraw,ImageFont
import os
root=Path(os.environ.get('SEM_DIC_BENCH_DIR','review/fast_s1/three'))
groups={'bmp_0':'BMP · standard','bmp_coarse':'BMP · filtered','tiff_0':'TIFF · standard','roi':'Simulated · ROI','full':'Simulated · full'}
methods=['CNN','Hybrid','Affine']
data={}
def read(path):
    with (root/path).open() as fp:return list(csv.DictReader(fp))
def group(key):
    return key if key in groups else key.split('_')[0]
def summary(rows,control):
    for k in groups:
        for m in (['LK_Affine'] if control else methods):
            a=[r for r in rows if group(r['case'])==k and r['method']==m]
            assert len(a)==(3 if control and k not in ('roi','full') else 6),(k,m,len(a))
            vals=lambda c:np.array([float(r[c]) for r in a])
            avg=lambda c,w:np.average(vals(c),weights=vals(w))
            t=vals('ms')
            row=dict(dataset=k,method=m,n=len(t),ms=np.median(t),min_ms=t.min(),max_ms=t.max(),p95_ms=np.percentile(t,95),
                epe=avg('epe','shared'),rmse=np.sqrt(np.average(vals('rmse')**2,weights=vals('common'))),
                vector_coverage=vals('vectors').sum()/vals('sites').sum(),strain_coverage=vals('strain_n').sum()/vals('gauges').sum(),
                common_min=vals('common').min(),common_max=vals('common').max(),within_001=vals('pass1').sum()/vals('common').sum())
            for key in ['registration_ms','seed_ms','affine_ms','strain_ms','iterations','corr90']:
                row[key]=np.median(vals(key)) if a[0][key] else ''
            data[k,m]=row
            print(k,m,*(round(row[c],6) for c in ('ms','epe','rmse','strain_coverage','within_001')))
runs=read('runs.csv')
assert runs and len(runs)%3==0
groups={k:v for k,v in groups.items() if any(group(r['case'])==k for r in runs)}
for i in range(0,len(runs),3):
    batch=runs[i:i+3]
    assert set(r['method'] for r in batch)==set(methods)
    for c in ('case','rep','shared','common','dx','dy','spatial'):
        assert len({r[c] for r in batch})==1
summary(runs,False)
if (root/'control.csv').exists():summary(read('control.csv'),True)
with (root/'summary.csv').open('w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=next(iter(data.values())).keys())
    w.writeheader();w.writerows(data.values())

# Same time scale for all full frames. ROI results are tabulated separately.
S=2
im=Image.new('RGB',(1080*S,684*S),'white')
d=ImageDraw.Draw(im)
def text(x,y,msg,size=15,col='#18364A',bold=False,anchor='lm'):
    font=ImageFont.truetype('C:/Windows/Fonts/'+('segoeuib' if bold else 'segoeui')+'.ttf',size*S)
    d.text((x*S,y*S),msg,font=font,fill=col,anchor=anchor)
def box(x,y,w,h,color):
    d.rectangle((x*S,y*S,(x+w)*S,(y+h)*S),fill=color)
text(24,30,'CPU time and measurement agreement',25,bold=True)
text(24,62,'4 threads   /   10 px pitch   /   circular strain radius 10   /   lower values are better',16)
box(20,86,1040,34,'#eaf0f3')
text(32,102,'Data and method',15,bold=True)
text(278,102,'Median per frame  (s)',15,bold=True)
text(906,102,'Vector EPE  (px)',15,bold=True,anchor='rm')
text(1047,102,'Strain RMSE',15,bold=True,anchor='rm')
keys=[k for k in groups if k!='roi']
scale=420/max(data[k,m]['ms'] for m in methods for k in keys)
for i,k in enumerate(keys):
    y=143+119*i
    text(32,y,groups[k]+'    /    '+('3072 × 2304' if k=='tiff_0' else '2048 × 1536'),16,bold=True)
    for j,(m,name,c) in enumerate(zip(methods,['CNN','CNN + affine','Affine only'],['#117C76','#3657A1','#A85421'])):
        yy=y+27+j*26
        r=data[k,m]
        text(45,yy,name,15,c,True)
        length=r['ms']*scale
        box(278,yy-6,length,12,c)
        text(290+length,yy,f"{r['ms']/1000:.3f}",15,bold=True)
        text(906,yy,f"{r['epe']:.4f}",16,anchor='rm')
        text(1047,yy,f"{r['rmse']:.6f}",16,anchor='rm')
    box(20,y+98,1040,1,'#d7e2ea')
text(24,626,'BMP and TIFF use Ncorr as a comparator. Simulated frames use known displacements on an Inconel texture.',15)
text(24,652,'Timing covers registration through strain. Image loading, reference setup, alerts, storage and display are excluded.',15)
if len(keys)==4:im.save(root/'benchmark.png')

def table(items):
    s=['| Input | Method | Median ms | Range ms | EPE px | Strain RMSE | Finite gauge coverage |','|---|---|---:|---:|---:|---:|---:|']
    for k in groups:
        for m in items:
            r=data[k,m]
            s.append(f"| {groups[k]} | {m.replace('_',' + ')} | {r['ms']:.1f} | {r['min_ms']:.1f}–{r['max_ms']:.1f} | {r['epe']:.5f} | {r['rmse']:.7f} | {r['strain_coverage']:.2%} |")
    return '\n'.join(s)
tables='## Three-way comparison\n\n'+table(methods)
if (root/'control.csv').exists():
    tables+='\n\n## Additional classical initialization check\n\nA separate run uses pyramidal Lucas–Kanade at 16 px pitch, median consensus and interpolation to 10 px to seed the same affine solver. This is a sensitivity test for the choice of initial guess. It includes the cost of LK, uses three repeats per experimental condition and one evaluation per synthetic pair. It ran separately after the main study and uses its own valid intersection with the comparator.\n\n'+table(['LK_Affine'])
(root/'tables.md').write_text(tables+'\n',encoding='utf-8')
