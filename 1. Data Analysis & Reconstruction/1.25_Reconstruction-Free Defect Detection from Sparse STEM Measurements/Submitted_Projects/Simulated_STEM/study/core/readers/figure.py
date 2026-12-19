"""Illustrate one deterministic example after its ranked lists are sealed. No network or assets."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import compare


def rgb(a, lo, hi):
    data = np.clip((np.nan_to_num(a, nan=lo)-lo)/(hi-lo),0.,1.)**.7
    # A common display window and exponent across all three panels.
    return np.rint(255*np.repeat(data[...,None],3,axis=2)).astype('uint8')


def picture(folder):
    """Only the analytic demonstration branch passes a folder to this function."""
    meta=json.loads((folder/'run.json').read_bytes())
    assert meta['synthetic_fixture'] and meta['evaluation_fields']==1
    packet=compare.readout.read(folder/'packet.npy')
    mask=compare.prescribed('20',1)
    assert np.array_equal(np.isfinite(packet),mask)
    geometry=compare.lattice.register(packet,mask)
    if not geometry['ok']:
        raise RuntimeError('Cannot verify the fixed drawing')
    completed=compare.reference.reconstruct(packet,mask,geometry)
    assert np.array_equal(completed[mask],packet[mask])
    # The dense illustration and truth are first used here for display and crop positioning.
    illustration=compare.field(folder/'example.npy')
    truth=compare.labels(folder/'example.txt')
    assert np.array_equal(illustration[mask],packet[mask])
    with (folder/'predictions.jsonl').open() as f:
        records=[json.loads(r) for r in f]
    direct,=[r['direct'] for r in records if r['stress']=='clean' and r['fraction']=='20']
    assert direct['status']=='issued'
    sites=np.array(direct['ranked'],float)[:direct['flags'],:2]
    # Center a 100 by 100 pixel crop on the drawn reference nearest the image center.
    center=truth[np.argmin(((truth-512.)**2).sum(axis=1))]
    x,y=(np.floor(center).astype(int)-50).clip(0,924)
    ix=np.s_[y:y+100,x:x+100]
    lo,hi=np.quantile(packet[mask],[.005,.998])
    assert hi>lo
    views=[rgb(a[ix],lo,hi) for a in (packet,completed,illustration)]
    views[0][~mask[ix]]=[10,38,48]
    image=Image.new('RGB',(1360,676),'#f2f6f5')
    pen=ImageDraw.Draw(image)
    def text(pos,label,size,color='#183541'):
        pen.text(pos,label,font=ImageFont.load_default(size=size),fill=color)
    text((36,20),'One field, two ways to read it',36)
    text((38,68),'Deterministic drawing   /   100 x 100 pixel detail   /   20% measured across the full field',22,'#46616a')
    ox=(38,479,920)
    captions=(('1   Sampled positions','Direct reads only these pixels.'),
              ('2   Image completion','Measured values stay unchanged.'),
              ('3   Check against the drawing','Reference display after scoring.'))
    top=172
    for x0,data,(lead,note) in zip(ox,views,captions):
        text((x0,108),lead,24,'#005d58')
        text((x0,140),note,19)
        im=Image.fromarray(data).resize((400,400),resample=Image.Resampling.NEAREST)
        image.paste(im,(x0,top))
    for values,kind in ((truth,'truth'),(sites,'direct')):
        for vx,vy in values:
            if not (x+4<=vx<x+96 and y+4<=vy<y+96):continue
            xx,yy=ox[2]+4*(vx-x),top+4*(vy-y)
            if kind=='truth':
                pen.ellipse((xx-15,yy-15,xx+15,yy+15),outline='#f5b85e',width=3)
            else:
                for width,c in ((5,'#062c35'),(3,'#39f4db')):
                    pen.line((xx-9,yy,xx+9,yy),fill=c,width=width)
                    pen.line((xx,yy-9,xx,yy+9),fill=c,width=width)
    pen.rectangle((38,598,63,623),fill='#0a2630')
    text((78,598),'Unmeasured position',19)
    pen.ellipse((479,598,503,622),outline='#ab5d03', width=3)
    text((517,598),'Drawn target',19)
    pen.line((920,610,944,610),fill='#007f73',width=3)
    pen.line((932,598,932,622),fill='#007f73',width=3)
    text((958,598),'Direct candidate',19)
    text((38,637),'A single annotated example. The displayed markers exclude the outer four pixels of this crop.',18,'#46616a')
    with (folder/'overview.png').open('xb') as f:
        image.save(f,'PNG')
