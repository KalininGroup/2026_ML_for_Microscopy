"""Measured F1 and assignment errors across all 12 held-out view indices."""
from .animation import *

def drawprofile(out):
    origin=EXTRA/'test/enhancement/by_stratum.json'
    data=json.loads(origin.read_text(encoding='utf-8'))
    rows=[data['noise-%02d'%j] for j in range(12)]
    assert all(v['images']==v['groups']==383 for v in rows)
    assert [r['f1_change']<0 for r in rows]==[True]*4+[False]*8
    raw=[v['raw']['f1'] for v in rows]
    sm=[v['gaussian']['f1'] for v in rows]
    frames=[]
    for i in [1,4,11]:
        im=base(632,'SYNTHETIC    /    383 SCENES PER INDEX','Smoothing helps at some noise levels')
        d=ImageDraw.Draw(im)
        def x(j):return 113+53*j
        def y(t):return 439-450*(t-.4)
        rect(im,x(i)-21,156,43,288,'wash')
        for j in (.4,.6,.8,1.):
            rect(im,93,round(y(j)),616,2,'line')
            label(im,84,y(j)-9,f'{j:.1f}',18,'mute','mono','rt')
        for series,color,boxshape in [(raw,'ink',True),(sm,'orange',False)]:
            dots=[(x(j),y(v)) for j,v in enumerate(series)]
            d.line(dots,fill=C(color),width=4,joint='curve')
            for j,(a,b) in enumerate(dots):
                r=7 if i!=j else 10
                (d.rectangle if boxshape else d.ellipse)([a-r,b-r,a+r,b+r],fill=C(color),outline=C('paper'),width=2)
        for j in range(12):label(im,x(j),451,f'{j:02d}',18,'teal' if i==j else 'mute','mono','mt')
        label(im,404,483,'View index',21,'mute','medium','mt')
        label(im,758,166,'INDEX '+f'{i:02d}'+'    /    POOLED F1',19,'teal','mono')
        for j,(name,values,color) in enumerate([('Raw',raw,'ink'),('Gaussian',sm,'orange')]):
            top=217+56*j
            if j: d.ellipse((758,top+6,776,top+24),fill=C(color))
            else:rect(im,758,top+6,19,19,color)
            label(im,793,top,name,28,color,'bold')
            label(im,1090,top,f'{values[i]:.4f}',29,color,'mono','rt')
        rect(im,758,324,331,1,'line')
        a=rows[i]['raw'];b=rows[i]['gaussian']
        for j,(key,name) in enumerate([('fp','Extras'),('fn','Misses')]):
            label(im,758,350+j*42,name,23,'text','medium')
            label(im,1090,350+j*42,f'{a[key]:,} → {b[key]:,}',21,'text','mono','rt')
        label(im,1090,450,'Raw → Gaussian, σ = 1 px',21,'mute','regular','rt')
        label(im,48,529,'The first four indices lost F1. The next eight gained F1. All 12 had lower mean error on shared matches.',22,'teal','bold','lt',1040)
        frames.append(im)
    save(out,'noise',frames,[4300,4000,4700],2)

if __name__=='__main__':drawprofile(MEDIA/'illustrations')
