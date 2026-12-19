from pathlib import Path
import json,zipfile,sys
import cv2,numpy as np,pandas as pd
from .morphology import extract_features
from PIL import Image
BASE=Path(__file__).resolve().parent
def save(out,name,img):
    im=Image.fromarray(img); im.thumbnail((1400,1400))
    im.save(out/(name+'.jpg'),quality=92)

def qc_preview(out,key,original,mask):
    binary=(mask>0).astype(np.uint8)
    h,w=binary.shape
    scale=min(1.,1400/max(h,w))
    size=round(w*scale),round(h*scale)
    gray=cv2.resize(original,size,interpolation=cv2.INTER_AREA)
    rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    radius=max(1,int(np.ceil(2/scale)))
    visible=cv2.dilate(binary,np.ones((2*radius+1,)*2,np.uint8))
    rgb[cv2.resize(visible,size,interpolation=cv2.INTER_NEAREST)>0]=[255,50,115]
    for name,pixels in [('overlay',rgb),('binary',binary*255)]:
        image=Image.fromarray(pixels).convert('RGB')
        strip=Image.new('RGB',(image.width,36+image.height),'#882239')
        strip.paste(image,(0,36))
        from PIL import ImageDraw
        ImageDraw.Draw(strip).text((10,10),'QC FAILED   /   REVIEW ONLY   /   DO NOT QUANTIFY',fill='white')
        strip.save(out/(key+'_'+name+'.png'))
    return round(100*float(binary.mean()),6)

def process(out,rows,links,case,method,s,img,a,status,v=None):
    key=case+'_'+method
    print(key,flush=True)
    if a.shape!=img.shape:raise ValueError(key)
    info=dict(case=case,method=method,nm_px=s,status=status,positive_px=int((a>0).sum()))
    rows.append(info)
    Image.fromarray((a>0).astype('uint8')).save(out/(key+'.png'))
    if v is not None:
        Image.fromarray((v>0).astype('uint8')*255).save(out/(key+'_valid.png'))
    if status=='QC failed':
        info['foreground_pct']=qc_preview(out,key,img,a)
        return
    m,p,g=extract_features(a,s,v,True)
    info.update(m)
    pd.DataFrame(p,columns=['x_px','y_px','component','width_nm']).to_csv(out/(key+'.csv.gz'),index=False,float_format='%.3f')
    links.extend([[case,method,*line] for line in g])
    rgb=cv2.cvtColor(img,cv2.COLOR_GRAY2RGB)
    ix=(a>0) if v is None else (a>0)&(v>0)
    rgb[ix]=rgb[ix]*.35+np.array([0,202,198])*.65
    save(out,key,rgb)
    rgb=cv2.cvtColor(img,cv2.COLOR_GRAY2RGB)
    # Fixed width scale in nm. Dilate only for display.
    field=np.zeros(a.shape,np.uint8)
    field[p[:,1].astype(int),p[:,0].astype(int)]=np.clip(p[:,3]*255/300,1,255)
    field=cv2.dilate(field,np.ones((7,7),np.uint8))
    ix=field>0
    if ix.any():rgb[ix]=cv2.applyColorMap(field[ix],cv2.COLORMAP_TURBO)[:,0,::-1]
    for x,y,u,w,_ in g:
        cv2.line(rgb,(x,y),(u,w),(255,60,205),4)
        cv2.circle(rgb,((x+u)//2,(y+w)//2),24,(255,60,205),3)
    save(out,key+'_width',rgb)

def finish(out,rows,links,pairs=None):
    pd.DataFrame(rows).to_csv(out/'features.csv',index=False)
    pd.DataFrame(links,columns=['case','method','x1','y1','x2','y2','distance_nm']).to_csv(out/'candidates.csv',index=False)
    df=pd.DataFrame(pairs) if pairs else pd.DataFrame(columns=["case","dice"]);df.to_csv(out/'paired.csv',index=False)
    data=pd.DataFrame(rows).to_json(orient='records')
    (out/'index.html').write_text((BASE/'viewer.html').read_text(encoding='utf8').replace('DATA_HERE',data),encoding='utf8')
