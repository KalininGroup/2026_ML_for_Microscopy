"""Synthetic SEM measurement series. All geometry is in pixels."""
from pathlib import Path
import cv2 as cv
import numpy as np
import csv

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data'/'SEM_50'
H,W=1536,2048


def generate():
    cv.setNumThreads(4)
    folder=OUT/'images'
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.iterdir()): raise FileExistsError(folder)
    rng=np.random.default_rng(45192)
    y,x=np.indices((H,W),dtype='f')
    def noise(s):
        a=cv.GaussianBlur(rng.standard_normal(x.shape,dtype='f'),(0,0),s)
        return a/a.std()
    base=103+9*noise(17)+11*noise(3)+9*noise(.8)
    for angle,pitch in ((.66,24.3),(-.91,23.7)):
        z=x*np.cos(angle)+y*np.sin(angle)+1.4*noise(29)+.32*noise(4)
        d=(z+pitch/2)%pitch-pitch/2
        base+=(64+14*noise(7))*np.exp(-.5*(d/1.48)**2)
    base+=8*noise(.5)
    bands=[(.61,720,13,3.8,2),(.61,916,19,-3.1,7),(-.68,805,16,3.5,10),(-.68,568,10,-2.8,16)]
    u=np.zeros_like(x)
    v=u.copy()
    terms=[]
    for a,c,w,amp,start in bands:
        normal=-(x-1024)*np.sin(a)+(y-c)*np.cos(a)
        terms.append(amp*np.tanh(normal/w))
    rows=[]
    for i in range(50):
        t=i/49
        dx,dy=32*t+2*np.sin(6*t),-20*t+2*np.sin(9*t)
        u[:]=dx+.009*t*(x-1024)
        v[:]=dy-.003*t*(y-768)
        for z,(a,c,w,amp,start) in zip(terms,bands):
            r=z*min(1,max(0,(i-start)/28))
            u+=r*np.cos(a)
            v+=r*np.sin(a)
        # Undo two independent vertical openings in the deformed plane.
        X=x-dx
        Y=y-dy
        gap=np.zeros_like(x)
        widths=[]
        for start,cx,cy,slope,rate in [(26,1050,770,-.18,13),(38,580,1050,.28,9)]:
            if i<start:
                widths.append(0)
                continue
            n=i-start
            half=55+rate*n
            width=min(14,3+.48*n)
            widths.append(width)
            taper=np.sqrt(np.clip(1-((X-cx)/half)**2,0,1))
            d=Y-(cy+slope*(X-cx)+5*np.sin((X-cx)/39)+1.2*np.sin(X/7))
            opening=.5*width*taper
            gap=np.maximum(gap,np.clip(opening+.5-abs(d),0,1)*(opening>0))
            Y=Y-np.sign(d)*opening
        target=np.stack((x,Y+dy),-1).astype('f')
        flow=np.stack((u,v),-1)
        pos=target-flow
        for _ in range(5):
            pos=target-cv.remap(flow,pos,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        img=cv.remap(base,pos,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
        img=img*(1-gap)+gap*6
        loss=min(1,max(0,(i-17)/5))
        if loss:
            alpha=loss*np.clip((1-((pos[...,0]-880)/81)**2-((pos[...,1]-636)/66)**2)*7,0,1)
            img=img*(1-alpha)+alpha*138
        sigma={12:1.6,13:3.3,14:4.2,15:2.1,34:2.6,35:3.5}.get(i,0)
        if sigma:
            img=cv.GaussianBlur(img,(0,0),sigma)
        if 21<=i<=30:
            alpha=np.clip((1-((x-1195)/94)**2-((y-915)/91)**2)*3,0,1)
            img+=alpha*(cv.GaussianBlur(img,(0,0),3)-img)
        img=img*(1+.045*np.sin(10*t))+rng.standard_normal(x.shape,dtype='f')*5
        name=f'SEM_{i:03}.tif'
        with (folder/name).open('xb') as f:
            f.write(cv.imencode('.tif',img.clip(0,255).astype('u1'),[cv.IMWRITE_TIFF_COMPRESSION,1])[1].tobytes())
        rows.append(dict(file=name,timestamp_s=2*i,force_N=30*i,crosshead_mm=round(i*.008,4),
            drift_x=dx,drift_y=dy,defocus_sigma=sigma,local_blur=int(21<=i<=30),loss=loss,
            crack1_max_px=widths[0],crack2_max_px=widths[1],new_crack=int(i>=26)))
        if i%10==9:print(i+1,flush=True)
    with (OUT/'schedule.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    generate()
