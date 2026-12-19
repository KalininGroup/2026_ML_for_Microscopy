"""Draw one spatial/support figure from the sealed overview and released summaries."""
from audit import HERE, np, read_reports
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from functools import lru_cache

DATA = read_reports()
W, H, S = 1640, 1304, 2
PAPER, INK, QUIET, GRID = '#ffffff', '#122c3f', '#445e70', '#d3dfe4'
TEAL, ORANGE, TRACE, DIM = '#007a70', '#ad421c', '#00efcc', '#d8e2e7'
base = Image.new('RGB', (W*S, H*S), PAPER)
canvas = ImageDraw.Draw(base)


def point(x, y):
    return round(x*S), round(y*S)


@lru_cache(None)
def font(size, weight):
    af = Path('/System/Library/Fonts/Avenir Next.ttc')
    if af.exists():
        return ImageFont.truetype(str(af),round(S*size),index={'b':0,'m':2,'r':5}[weight])
    from matplotlib import get_data_path
    mpldata = Path(get_data_path())/'fonts'/'ttf'
    return ImageFont.truetype(str(mpldata/('DejaVuSans-Bold.ttf' if weight == 'b' else 'DejaVuSans.ttf')),
                              round(S*size*.92))


def label(x,y,t,size=22,weight='r',color=INK,anchor='lm'):
    f = font(size,weight)
    xy = point(x,y)
    box = canvas.textbbox(xy,t,font=f,anchor=anchor)
    assert box[0]>=0 and box[1]>=0 and box[2]<=W*S and box[3]<=H*S, (t,box)
    canvas.text(xy,t,font=f,fill=color,anchor=anchor)


def line(x0,y0,x1,y1,c=GRID,w=1.5):
    canvas.line([point(x0,y0),point(x1,y1)],fill=c,width=round(w*S))


def rect(x0,y0,x1,y1,c):
    canvas.rectangle([point(x0,y0),point(x1,y1)],fill=c)


def cross(x,y,c=ORANGE):
    for v in (-1,1):
        line(x-6,y-v*6,x+6,y+v*6,c,4)


def grey(values):
    # Identical display levels for both maps. Positive height is lighter.
    scaled = np.clip((values+8)/16,0.,1.)
    low,high = np.array([22.,34.,46.]),np.array([249.,245.,231.])
    return np.uint8(np.round(low + scaled[...,None]*(high-low)))


def spatial(row, x, y, side=368):
    heights = row['height']
    # Remove first-order affine background per line for display only.
    coords = np.arange(256,dtype=float)-127.5
    background = heights.mean(axis=1,keepdims=True) + (
        (heights*coords).sum(axis=1,keepdims=True)/np.square(coords).sum())*coords
    field = Image.fromarray(grey((heights-background)[::-1]))
    field = field.resize((side*S,side*S),Image.Resampling.NEAREST)
    base.paste(field,point(x,y))
    # Trace pixel faces inside the window. Keep the out-of-view end open.
    mask = np.pad(row['mask'][::-1],1)
    d = side/256
    faces = []
    for i,j in zip(*np.where(mask[1:,1:-1]!=mask[:-1,1:-1])):
        if 0 < i < 256:
            faces.append((x+j*d,y+i*d,x+(j+1)*d,y+i*d))
    for i,j in zip(*np.where(mask[1:-1,1:]!=mask[1:-1,:-1])):
        if 0 < j < 256:
            faces.append((x+j*d,y+i*d,x+j*d,y+(i+1)*d))
    for c,w in [(INK,4.5),(TRACE,2.5)]:
        for f in faces:
            line(*f,c,w)
    for n in (0,5,10):
        xx = x+side*n/10
        yy = y+side*(1-n/10)
        line(xx,y+side,xx,y+side+8,QUIET,1.5)
        line(x-8,yy,x,yy,QUIET,1.5)
        label(xx,y+side+26,str(n),18,'r',QUIET,'mm')
        label(x-14,yy,str(n),18,'r',QUIET,'rm')
    label(x+side/2,y+side+52,'Column position (µm)',19,'m',QUIET,'mm')
    plane = Image.new('RGBA',(round(218*S),36*S))
    ImageDraw.Draw(plane).text(point(109,18),'Row position (µm)',font=font(19,'m'),
                               anchor='mm',fill=QUIET)
    plane = plane.transpose(Image.Transpose.ROTATE_90)
    base.paste(plane,point(x-84,y+(side-218)/2),plane)


def area_panel(row,y):
    a,b=864,1472
    label(538,y,'Area (µm²)',22,'b')
    for n in range(0,31,5):
        x=a+(b-a)*n/30
        label(x,y,str(n),18,'m',QUIET,'mm')
        line(x,y+18,x,y+163,GRID,1.2)
    closest = {'raw_phase':'Raw phase path', 'to_first':'Path relative to cycle 1'}[row['closest']]
    items = [('Visible mask','visible',TEAL),('Published worn strip','published',INK),
             ('Line-time path','line_area',ORANGE),(closest,'closest_area',ORANGE)]
    for i,(name,attr,col) in enumerate(items):
        yy=y+35+i*36
        value=row[attr]
        x=a+(b-a)*value/30
        label(538,yy,name,21,'m',col)
        line(a,yy,b,yy,'#e4ebee',1)
        if i==0:
            canvas.ellipse([point(x-8,yy-8),point(x+8,yy+8)],fill=col)
        elif i==1:
            canvas.polygon([point(x-9,yy),point(x,yy-9),point(x+9,yy),point(x,yy+9)],fill=col)
        else:
            cross(x,yy)
        label(1574,yy,f'{value:.2f}',22,'b',col,'rm')


def links(row,y):
    a,b=864,1472
    label(538,y,'Adjacent cycles',22,'b')
    label(1574,y,'Links',18,'m',QUIET,'rm')
    pitch=(b-a)/29
    for i in (1,5,10,15,20,25,30):
        x=a+(i-1)*pitch
        label(x,y,str(i),18,'m',QUIET,'mm')
        line(x,y+14,x,y+90,GRID,1)
    for n,(name,code) in enumerate([('Line-time fit','line_time'),('Same-direction fit','direction_only')]):
        yy=y+36+36*n
        good=row['local'][code]['supported_links']
        label(538,yy,name,21,'m')
        for i in range(1,30):
            x=a+(i-1)*pitch
            rect(x+1.1,yy-9,x+pitch-1.1,yy+9,TEAL if i in good else DIM)
            if i not in good:
                line(x+5,yy+5,x+pitch-5,yy-5,QUIET,1.4)
        label(1574,yy,f'{len(good)}/29',22,'b',INK,'rm')


label(64,52,'Which AFM cycles can be compared?',46,'b')
label(64,103,'Neither 30-cycle recording supports a complete trajectory.',25,'m',QUIET)
rect(1104,28,1126,48,TEAL)
label(1142,39,'Local link passes',20,'m')
rect(1370,28,1392,48,DIM)
line(1375,43,1387,33,QUIET,1.8)
label(1405,39,'Withhold link',20,'m')
cross(1115,82)
label(1142,82,'Unsupported whole-path area',20,'m',ORANGE)
line(64,133,1576,133,INK,2)

for i,(mat,record) in enumerate(DATA.items()):
    y=198+522*i
    heading=('LSFO    /    Primary case','LSMO    /    Exploratory case')[i]
    summary=('The visible patch reaches the top edge.','The patch is smaller than one 4 µm² scan.')[i]
    label(108,y-31,heading,25,'b')
    label(538,y-31,summary,27,'b')
    spatial(record,108,y)
    area_panel(record,y+18)
    links(record,y+220)
    blocks=record['local']['line_time']['blocks']
    span=',  '.join(f'{p}–{q}' for p,q in blocks)
    label(538,y+355,'Separate line-time intervals',21,'m',QUIET)
    label(864,y+355,span,26,'b',TEAL)
    reason=('No corroborated bridge from 1 to 2 or from 9 to 10.',
            'Two estimates linking cycles 16 and 18 disagree by 1.14 µm.')[i]
    label(538,y+395,reason,21,'r',QUIET)
    if i==0:
        line(64,y+452,1576,y+452,GRID,1.5)

line(64,1161,1576,1161,INK,1.8)
strip = Image.fromarray(grey(np.linspace(-8,8,360*S)[None,:]))
base.paste(strip.resize((360*S,14*S),Image.Resampling.NEAREST),point(108,1177))
for x,t in [(108,'−8'),(288,'0'),(468,'+8')]:
    label(x,1210,t,17,'m',QUIET,'mm')
label(288,1237,'Relative height (nm)',19,'m',INK,'mm')
line(540,1187,572,1187,INK,8)
line(540,1187,572,1187,TRACE,4)
label(585,1187,'Visible-mask boundary on the final map. Each scan row is leveled for display.',20,'m')
label(538,1223,'Crosses compare the line-time fit with the control closest to the published area.',19,'r',QUIET)
label(538,1249,'Local checks reuse the fit’s images. A passing link cannot confirm physical motion.',19,'r',QUIET)
label(64,1283,'Data adapted from Maksumov et al. (2026), Jülich DATA v1, doi.org/10.26165/JUELICH-DATA/PW9ZQQ, CC BY 4.0. Published areas from doi.org/10.1002/celc.202500426.',17,'m',QUIET)
base.resize((W,H),Image.Resampling.LANCZOS).save(HERE/'external-support.png',compress_level=5)
