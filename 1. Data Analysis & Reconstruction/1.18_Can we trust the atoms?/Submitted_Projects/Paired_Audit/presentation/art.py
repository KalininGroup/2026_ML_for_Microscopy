"""Scientific illustration primitives. Microscopy images come from cited data.
Run from the root with python -m presentation.art. Set ATOM_STUDY_HOME if needed.
Francisco Angulo de Lafuente, MIT.
"""
from __future__ import annotations
import bootstrap_paths
from pathlib import Path
from functools import lru_cache
import os,json,csv,math,io
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from atoms_challenge.baseline import predict
from atoms_challenge.metrics import match_coordinates,localization_metrics
from atoms_challenge.data import read_manifest, read_sample
from study.model import ARMS, RESERVOIRS, make_patches
HOME=Path(os.environ.get('ATOM_STUDY_HOME','.')).resolve()
DATA=Path(os.environ.get('ATOM_STUDY_DATA',HOME/'data'))
RES=Path(os.environ.get('ATOM_STUDY_RESULTS',HOME/'results'))
EXTRA=Path(os.environ.get('ATOM_STUDY_EXTRA',HOME/'extra'))
MEDIA=HOME/'media'
TYPE=MEDIA/'fonts'
FIG=MEDIA/'plates'
FIG.mkdir(exist_ok=True,parents=True)
SAMPLE='particlelocseg-ladder-00170-noise-00'
STEM='particlelocseg-experimental-00000-original'
COLORS={'paper':'#f8f7f1','ink':'#102e38','deep':'#08232c','text':'#203f49','mute':'#47626a',
        'line':'#bbc9c6','teal':'#006e66','sea':'#09a994','light':'#5de9d2','gold':'#ffd170',
        'orange':'#b94124','coral':'#ff8065','blue':'#245a86','wash':'#e2efe9','sand':'#f6eadb',
        'white':'#ffffff','night':'#071e27'}
ARM_NAMES=['Starter','Stability','Fitted confidence','Patches','PixelFlow']
PAL=['#ba4829','#796195','#597781','#34618f','#016c60']
LAB='Agnuxo1Lab'
AUTHOR='Francisco Angulo de Lafuente'
ORCID='0009-0001-1634-7063'
HASH='a84017a044e4102ea8fc28505a77a67c5a0a32cd'
FONT={'regular':'SourceSans3-400.ttf','medium':'SourceSans3-500.ttf','bold':'SourceSans3-600.ttf','strong':'SourceSans3-700.ttf',
      'serif':'SourceSerif4-400.ttf','display':'SourceSerif4-600.ttf','mono':'IBMPlexMono-Medium.ttf'}
@lru_cache(maxsize=180)
def face(k,sz):
    return ImageFont.truetype(str(TYPE/FONT[k]),round(sz))
def C(k):
    return COLORS.get(k,k)
def readjson(p):
    return Path(p).read_text(encoding='utf-8-sig')
def data_json(p):
    return json.loads(readjson(p))
def rows(p):
    with Path(p).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
@lru_cache(maxsize=4)
def index(ds):
    return {r['image_id']:r for r in read_manifest(DATA/ds)}
@lru_cache(maxsize=42)
def frame(image_id,sigma=0.):
    ds='wei' if image_id.startswith('wei-') else ('experimental' if 'experimental' in image_id else 'ladder')
    img,xy=read_sample(DATA/ds,index(ds)[image_id])
    pred=predict(img,float(sigma))
    ij,dist=match_coordinates(pred['xy'],xy)
    return dict(id=image_id,source=ds,image=img,ref=xy,det=pred,pairs=ij,dist=dist,
                metrics=localization_metrics(pred['xy'],xy))

def backdrop(arr):
    return Image.fromarray(np.rint(255*np.clip(arr,0,1)**.78).astype('uint8')).convert('RGB')

def microscope(f,side=900,box=None,overlay='all',focus=None,review=None,region=None):
    """box gives the left and upper pixel indices followed by width and height."""
    arr=f['det']['processed'];h,w=arr.shape
    x,y,b,d=(0,0,w,h) if box is None else box
    assert x>=0 and y>=0 and x+b<=w and y+d<=h
    S=2;sw=side*S;sh=round(d/b*sw)
    img=backdrop(arr[y:y+d,x:x+b]).resize((sw,sh),Image.Resampling.NEAREST)
    draw=ImageDraw.Draw(img)
    fac=sw/b
    def where(xx,yy):return (xx-x+.5)*fac,(yy-y+.5)*fac
    def hit(xx,yy):return x-.5<=xx<x+b-.5 and y-.5<=yy<y+d-.5
    def stroke(points,col,pen):
        draw.line(points,fill='#081620',width=max(3,round(1.7*pen)),joint='curve')
        draw.line(points,fill=col,width=pen,joint='curve')
    def cross(a,b,col,pen):
        for size,border in ((round(pen*2.15),'#081620'),(pen,col)):
            for points in (a,b):draw.line(points,fill=border,width=size)
    def ring(cx,cy,r,col,pen):
        for size,border in ((pen*2,'#061b23'),(pen,col)):
            v=r+size/2
            draw.ellipse([cx-v,cy-v,cx+v,cy+v],outline=border,width=size)
    r=min(sw*.025,max(sw*.004,1.97*fac))
    pen=max(2,round(r*(.28 if f['id']==SAMPLE else .23)));r=max(r,2*pen)
    matched=set(f['pairs'][:,1]);found=set(f['pairs'][:,0])
    if overlay in ('all','missed','references','matched'):
        for j,(xx,yy) in enumerate(f['ref']):
            if not hit(xx,yy):continue
            u,v=where(xx,yy)
            if j in matched and overlay!='missed':
                ring(u,v,r,'#48efd0',pen)
            if j not in matched and overlay in ('all','missed','references'):
                ring(u,v,r,'#ff8366',pen)
                q=r*.59
                cross([(u-q,v-q),(u+q,v+q)],[(u-q,v+q),(u+q,v-q)],'#ff8065',pen)
    if overlay in ('all','predictions','matched','review'):
        for j,(xx,yy) in enumerate(f['det']['xy']):
            if not hit(xx,yy):continue
            u,v=where(xx,yy)
            if j in found or overlay in ('predictions','review'):
                q=r*(.92 if overlay=='predictions' else .68)
                cross([(u-q,v),(u+q,v)],[(u,v-q),(u,v+q)],'white',round(pen*(1.55 if overlay=='predictions' else 1.10)))
            elif overlay=='all':
                stroke([(u-r,v),(u,v-r),(u+r,v),(u,v+r),(u-r,v)],'#ffd052',pen)
            if review is not None and j in review:
                q=r*1.35
                stroke([(u-q,v-q),(u+q,v-q),(u+q,v+q),(u-q,v+q),(u-q,v-q)],'#cd9fff',pen)
    if region:
        left,top,rx,by=region
        u,v=where(left,top);a,t=where(rx,by)
        stroke([(u,v),(a,v),(a,t),(u,t),(u,v)],'#ffd172',max(3,round(sw*.003)))
    if focus is not None:
        u,v=where(*f['ref'][focus]);sz=sw*.0086
        ring(u,v,r*1.98,'#ffda56',int(sz))
        stroke([(u,v-r*1.98),(u,v-r*2.7),(u+1.25*r,v-r*3.52)],'#ffda56',int(sz))
    return img.resize((side,round(sh/2)),Image.Resampling.LANCZOS)
def patch_image(values,side,life=False):
    a=values.reshape(9,9)
    im=Image.new('RGB',(side,side),'#112c36')
    d=ImageDraw.Draw(im)
    for i in range(9):
        for j in range(9):
            c=a[i,j]
            v=int(round(c*255))
            fill=(('#122d38' if i in (0,8) or j in (0,8) else ('#6cedd3' if c else '#204857')) if life else (v,v,v))
            d.rectangle((round(side*j/9)+1,round(side*i/9)+1,round(side*(j+1)/9)-2,round(side*(i+1)/9)-2),fill=fill)
    return im

def audit_patch():
    # Teaching example selected for containing disagreements in both directions.
    table=RES/'test'
    selected='particlelocseg-ladder-00406-noise-11'
    i=next(i for i,r in enumerate(rows(table/'images.csv')) if r['image_id']==selected)
    arrays={}
    with np.load(table/'columns.npz',allow_pickle=False) as nd:
        ii=nd['image_index'];col=nd['column']
        scene=np.flatnonzero(ii==i)
        for k in ('pixelflow','patch'):
            x=nd[k];idx=np.lexsort((col,ii,-x))
            flagged=np.zeros(len(x),bool);flagged[idx[len(idx)-len(idx)//10:]]=True
            arrays[k]=flagged
        y=nd['matched'];pf=arrays['pixelflow'];pu=arrays['patch']
        picks={}
        for tag,good in (('active',None),('hit',0),('false',1)):
            cand=scene[col[scene]==61] if good is None else scene[pf[scene]&~pu[scene]&(y[scene]==good)]
            assert len(cand)
            z=cand[0]
            picks[tag]=dict(image_id=selected,column=int(col[z]),matched=int(y[z]),active=[],
                x=float(nd['xy'][z,0]),y=float(nd['xy'][z,1]),patch=float(nd['patch'][z]),pixelflow=float(nd['pixelflow'][z]))
    f=frame(selected)
    for tag,p in picks.items():
        feature=make_patches(f['det'])[p['column']][None,:]
        patch_image(feature,360).save(FIG/('patch-'+tag+'.png'))
        for r,t in enumerate((25,50,75)):
            evolved=RESERVOIRS[r].transform(feature)[0]
            p['active'].append(int(evolved.reshape(9,9)[1:8,1:8].sum()))
            patch_image(evolved,360,True).save(FIG/f'patch-{tag}-{t}.png')
    (FIG/'patch-examples.json').write_text(json.dumps(picks,indent=2))
    return picks

def make():
    records={}
    cases=[('s170',SAMPLE,None,None),('e000',STEM,None,None),('detail',STEM,(33,21,56,56),0)]
    for slug,im,box,focus in cases:
        for sigma in ([0] if slug=='s170' else [0,1]):
            f=frame(im,sigma)
            name=slug+('-g' if sigma else '')
            records[name]=dict(image_id=im,sigma=sigma,crop=box,focus_reference=focus,**f['metrics'])
            for mode in ('raw','all','matched','predictions'):
                pic=microscope(f,960,box,mode,focus if mode=='all' else None)
                pic.save(FIG/f'{name}-{mode}.png')
    for n in (1,2,4,6,8,10,11):
        f=frame(SAMPLE[:-2]+f'{n:02d}')
        microscope(f,660,None,'all').save(FIG/f'v{n:02d}.png')
    records['disagreements']=audit_patch()
    (FIG/'sources.json').write_text(json.dumps(records,indent=2)+'\n')
    print('plates',len(list(FIG.glob('*.png'))))
if __name__=='__main__':make()
