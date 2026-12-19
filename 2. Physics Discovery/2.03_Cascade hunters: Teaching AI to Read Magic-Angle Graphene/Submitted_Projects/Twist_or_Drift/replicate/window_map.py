"""Build the landing figure directly from profiled crop decisions."""
import json,sys,argparse
from pathlib import Path
from xml.sax.saxutils import escape

def matrix(blocks):
    z={}
    for name in ['native_qmc','native_ipt105','native_ipt104','native_ipt106']:
        items=blocks[name]
        ref=items[0]['profiled']['survey'][0]
        assert all(t['profiled']['survey'][0]==ref for t in items)
        look={(v['bias_limit_mV'],v['left_V']):v['profiled']['target'][0] for v in items if v['left_V'] is not None}
        assert len(look)==196
        z[name]=dict(survey=ref,angles=[[look[b,g] for g in range(-32,17)] for b in (40,30,20,10)])
    return z

def document(data):
    muted='#a5bcc6';white='#f6faf8';gold='#ffd07c';teal='#62d8c6'
    col=[teal,'#2c4958',gold]
    root=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="542" viewBox="0 0 1200 542" role="img" aria-labelledby="heading summary">',
          '<title id="heading">Can cropping alone change a fitted angle?</title>',
          '<desc id="summary">196 crops per simulated map. 177 angle changes with CT-QMC, 38 with intermediate IPT, none for either exact template.</desc>']
    def text(x,y,s,size=18,color=white,bold=False,anchor='start',space=0):
        weight=700 if bold else 400
        root.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-family="DejaVu Sans, Arial, sans-serif" font-weight="{weight}" font-size="{size}" letter-spacing="{space}">{escape(s)}</text>')
    def rect(x,y,w,h,fill,r=0):
        root.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
    rect(0,0,1200,542,'#0c1c2a',14)
    text(34,39,'CASCADE HUNTERS    /    2.3',15,teal,True,space=2)
    text(34,87,'Can cropping alone change a fitted angle?',36,white,True,space=-1.05)
    text(35,120,'Each tile is one crop of a noiseless simulation. Colour compares the fit with the full map.',20,muted)
    text(35,168,'SIMULATED SOURCE',14,muted,True,space=1.25)
    text(281,168,'±mV',15,muted,True,'end')
    for xx,n,f in zip((313,490,708),['Lower angle','Same angle','Higher angle'],col):
        rect(xx,155,15,15,f,3)
        text(xx+25,168,n,17,white)
    text(1164,168,'CHANGED',14,muted,True,'end',1.25)
    for i,(tag,label,note,count) in enumerate([('native_qmc','CT-QMC','Different solver',177),
                     ('native_ipt105','IPT at 1.05°','Between templates',38),
                     ('native_ipt104','IPT at 1.04°','Exact template',0)]):
        y=188+96*i
        item=data[tag]
        text(35,y+31,label,23,white,True)
        text(35,y+56,note,17,muted)
        moved=0
        paths=[[],[],[]]
        for j,row in enumerate(item['angles']):
            text(281,y+14+19*j,str(40-10*j),15,muted,False,'end')
            for k,value in enumerate(row):
                color=int(value>item['survey'])-int(value<item['survey'])+1
                paths[color].append(f'M{306+k*15} {y+19*j}h13v17h-13z')
                moved+=int(value!=item['survey'])
        for c,paths1 in zip(col,paths):
            if paths1:root.append('<path fill="'+c+'" d="'+' '.join(paths1)+'"/>')
        assert moved==count
        text(1164,y+34,str(moved),34,gold if moved else teal,True,'end')
        text(1163,y+59,'of 196',17,muted,False,'end')
    for j in range(0,49,8):
        text(312+j*15,479,str(j-32).replace('-','−'),15,muted,False,'middle')
    text(674,507,'Left edge of the 16 V gate window',17,white,False,'middle')
    u=data['native_ipt106']
    assert all(v==u['survey'] for row in u['angles'] for v in row)
    text(35,519,'Also 0 at 1.06°',16,teal)
    return '\n'.join(root+['</svg>'])+'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--export',type=Path)
    a=p.parse_args()
    o=json.loads(a.source.read_text())
    d=matrix(o['samples']) if 'samples' in o else o
    if a.export:a.export.write_text(json.dumps(d,indent=1)+'\n')
    a.out.write_text(document(d))
