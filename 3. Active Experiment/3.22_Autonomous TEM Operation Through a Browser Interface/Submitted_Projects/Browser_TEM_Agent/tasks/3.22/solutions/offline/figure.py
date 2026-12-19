"""Diagnostic contact sheet from saved output, without new policy calls."""
from pathlib import Path
import json
import sys
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont
from calibrate import Archive

ROOT=Path(__file__).resolve().parent
archive=Archive(sys.argv[1])
rows=json.loads((ROOT/'results/guard.json').read_text())['recorded']['e04']
canvas=Image.new('RGB',(1260,846),'#f5f6f2')
draw=ImageDraw.Draw(canvas)
dark='#172839'
green='#00725b'
rust='#ac3b18'
quiet='#495e70'


def text(x,y,label,size,color=dark,bold=False):
    for font in ['/System/Library/Fonts/HelveticaNeue.ttc','DejaVuSans.ttf']:
        try:
            face=ImageFont.truetype(font,size,index=1 if bold and font.endswith('ttc') else 0)
            break
        except OSError:
            face=ImageFont.load_default(size)
    draw.text((x,y),label,font=face,fill=color)


text(42,25,'03-au-hrtem    /    RECORDED EPISODE 04',17,quiet,True)
text(42,58,'Recovering focus and confirming both goals',35,dark,True)
text(42,115,'F12 report',18,quiet)
text(413,115,'F8 defocus',18,quiet)
text(588,115,'F8 intensity',18,quiet)
text(790,115,'Observed change and next action',18,quiet)
steps=[
 (5,'Starting point','Request F then S to decrease focus.',dark),
 (6,'Reversed turn','W moved focus to -10 nm. Request F then S.',rust),
 (7,'Focus restored','Back at -15 nm. Continue toward -60 nm.',green),
 (22,'Both goals checked early','21.00 /m is above target. Request I then S.',rust),
 (28,'Target reached at 37 s','Both settings match. Reopen the report.',dark),
 (29,'Confirmed at 40 s','Both marks and Lab complete still agree.',green)
]
for i,(index,title,subtitle,color) in enumerate(steps):
    y=153+i*101
    draw.line((42,y-7,1218,y-7),fill='#cdd6d9')
    image=Image.open(BytesIO(archive.read(f'e04/{index:03}.png'))).convert('RGB')
    for box,x,dy,scale in [((19,101,365,177),42,4,1),((493,439,559,465),413,16,2),
                           ((777,411,861,437),588,16,2)]:
        crop=image.crop(box)
        canvas.paste(crop.resize((crop.width*scale,crop.height*scale),Image.Resampling.NEAREST),(x,y+dy))
    text(790,y+3,f'{index:03}   {title}',21,color,True)
    text(790,y+34,subtitle,18)
    text(790,y+60,'Agent   '+rows[index]['action'].upper(),15,quiet)
text(42,773,'Recorded PNG crops   /   Numeric fields enlarged 2x   /   Agent outputs from saved replay',16,quiet)
text(42,801,'20.70 /m is a calibrated setting. The two checkmarks persist after overshoot.',16,quiet)
canvas.save(ROOT/'results/recovery.png')
