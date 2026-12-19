"""Animated evidence summaries, with a static equivalent for each GIF."""
from .art import *
TW=1140
def label(img,x,y,s,size=24,color='ink',font='regular',anchor='lt',maxw=None):
    draw=ImageDraw.Draw(img);f=face(font,size)
    if maxw is not None and draw.textlength(s,font=f)>maxw+.1:
        raise ValueError(f'Text width {draw.textlength(s,font=f):.0f}/{maxw}: {s}')
    draw.text((int(x),int(y)),s,font=f,anchor=anchor,fill=C(color))
def rect(img,x,y,w,h,c):ImageDraw.Draw(img).rectangle([x,y,x+w-1,y+h-1],fill=C(c))
def plate(img,name,x,y,width):
    im=Image.open(FIG/(name+'.png')).convert('RGB')
    img.paste(im.resize((width,round(im.height*width/im.width)),Image.Resampling.LANCZOS),(x,y))
def base(h,idx,title,dark=False):
    bg,fg,teal,line=('deep','paper','light','#41616c') if dark else ('paper','ink','teal','line')
    img=Image.new('RGB',(TW,h),C(bg))
    label(img,48,30,'AGNUXO1LAB    /    STEM    ·    1.18',18,teal,'mono')
    label(img,TW-48,30,idx,18,fg,'mono','rt')
    rect(img,48,64,TW-96,2,line)
    label(img,48,89,title,46,fg,'display','lt',TW-98)
    rect(img,48,h-60,TW-96,1,line)
    label(img,48,h-41,'Francisco Angulo de Lafuente   /   Agnuxo1Lab',18,fg,'medium')
    label(img,TW-48,h-41,'H. Eliasson  ·  CC BY 4.0  ·  Zenodo 10887716',16,fg,'mono','rt')
    return img
def save(out,name,frames,durations,static=-1):
    out.mkdir(exist_ok=True,parents=True)
    frames[static].save(out/(name+'.png'))
    seq=[a.quantize(colors=232,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE) for a in frames]
    seq[0].save(out/(name+'.gif'),save_all=True,append_images=seq[1:],duration=durations,loop=0,disposal=2,optimize=False)
    print(name,len(seq),sum(durations))
def header(out):
    frames=[]
    for i,(mode,heading,txt,small,explain) in enumerate([
        ('raw','Can we trust the atoms?','59','reference columns','This held-out synthetic scene has two regions.'),
        ('predictions','Can we trust the atoms?','31','detected columns','All 31 predictions match within two pixels.'),
        ('all','Can we trust the atoms?','28','missed columns','Rank score 0.9989. The image passes the filter.')]):
        im=base(648,'SYNTHETIC    /    SCENE 170    ·    VIEW 00',heading,True)
        plate(im,'s170-'+mode,49,164,397)
        label(im,498,178,['REFERENCE SET','FIXED RAW DETECTOR','PIXELFLOW REVIEW'][i],19,'light','mono')
        label(im,493,209,txt,118,['white','light','coral'][i],'display')
        label(im,498,345,small,39,'paper','bold')
        label(im,498,411,explain,25,'paper','regular','lt',584)
        label(im,498,466,['Pixel intensities shown without overlays.','White crosses mark the detected positions.','Coral crosses show the missed references.'][i],24,'#c4d6db','regular','lt',584)
        label(im,498,512,['Each view is evaluated as one image.','Precision 1.000   /   Recall 0.525','F1 0.689   /   Failure threshold 0.800'][i],21,'gold','mono','lt',587)
        frames.append(im)
    save(out,'header',frames,[1900,2100,3800])
def zoom(out):
    frames=[]
    for i in [0,1]:
        im=base(623,'EXPERIMENTAL    /    IMAGE 00000','A sharper coordinate can cost a detection')
        name='detail-g' if i else 'detail'
        plate(im,name+'-all',48,164,365)
        label(im,452,169,'Gaussian, σ = 1 px' if i else 'Raw image',31,'ink','bold')
        label(im,452,222,'Reference 0   /   same 56 × 56 px area',21,'mute','mono')
        x0=452;w=525;y0=305
        rect(im,x0,y0,w,18,'#dee6e0')
        value=[.31145915764379045,.22463509469791682][i]
        rect(im,x0,y0,round(w*value/.4),18,'orange' if i else 'teal')
        t=x0+round(.25/.4*w)
        rect(im,t-1,y0-14,3,44,'ink')
        label(im,t,y0-22,'0.25 threshold',18,'ink','medium','mb')
        label(im,452,353,f'{value:.3f}',47,'orange' if i else 'teal','display')
        label(im,595,369,'maximum within 2 px',25,'ink','regular')
        label(im,452,435,'The smoothed peak falls below threshold.' if i else 'The detector matches this reference.',27,'ink','bold','lt',648)
        label(im,452,482,'Across 702 labels, raw alone matched 28. Gaussian alone matched 2.',20,'mute','regular','lt',642)
        label(im,452,519,'Gold ring = reference 0    /    Coral × = missed',19,'teal','mono')
        frames.append(im)
    save(out,'smoothing',frames,[3200,3700])
def coverage(out):
    records=rows(RES/'test'/'selective.csv')
    frames=[]
    for pct in [25,50,75,100]:
        x=[r for r in records if round(100*float(r['coverage']))==pct]
        assert [r['method'] for r in x]==list(ARMS)
        n=int(x[0]['accepted_images'])
        im=base(616,'HELD-OUT    /    383 SYNTHETIC SCENES','How many failed images get through?')
        label(im,48,157,f'{pct}% coverage    /    {n:,} of 4,596 views retained',25,'teal','bold')
        label(im,1092,163,'Failure = F1 below 0.8',19,'mute','mono','rt')
        for i,r in enumerate(x):
            y=223+58*i
            count=round(float(r['accepted_failure_rate'])*n)
            label(im,48,y,ARM_NAMES[i],24,'ink','bold' if i==4 else 'regular')
            rect(im,265,y+5,671,17,'#dfe8e3')
            if count: rect(im,265,y+5,max(2,round(671*count/1261)),17,PAL[i])
            label(im,1088,y,f'{count:,}',24,'ink','mono','rt')
        label(im,48,508,'The locked comparison is 50%. All rankings use the same coordinates.',21,'mute','regular')
        frames.append(im)
    save(out,'coverage',frames,[1800,4100,2200,2400],1)
def patch(out):
    records=data_json(FIG/'patch-examples.json')
    frames=[]
    for key in ('active','hit','false'):
        p=records[key]
        img=base(608,'SYNTHETIC   /   SCENE 406    ·    VIEW 11','What does PixelFlow see in a patch?',True)
        for j,s in enumerate(['','-25','-50','-75']):
            x=49+j*271
            plate(img,'patch-'+key+s,x,163,218)
            label(img,x,399,['9 × 9 input','t .25','t .50','t .75'][j]+(f'  /  {p["active"][j-1]} on' if j else ''),20,'paper','mono')
        label(img,49,456,'Column '+str(p['column'])+('   /   One step per threshold' if key=='active' else ('   /   A useful alert' if key=='hit' else '   /   A false alert')),27,'light' if key=='hit' else 'coral','bold')
        label(img,1091,456,f'Patch score {p["patch"]:.3f}    ·    PixelFlow {p["pixelflow"]:.3f}',20,'paper','mono','rt')
        label(img,49,504,'Teal cells are active. We summarize four inner rings and mask the outside edge.' if key=='active' else 'PixelFlow flagged this '+('unmatched' if key=='hit' else 'matched')+' prediction. The plain patch model passed it.',22,'paper','regular','lt',1040)
        frames.append(img)
    save(out,'patch',frames,[3750,3300,3600],0)

def main():
    out=MEDIA/'illustrations'
    for f in (header,zoom,coverage,patch):f(out)
if __name__=='__main__':main()
