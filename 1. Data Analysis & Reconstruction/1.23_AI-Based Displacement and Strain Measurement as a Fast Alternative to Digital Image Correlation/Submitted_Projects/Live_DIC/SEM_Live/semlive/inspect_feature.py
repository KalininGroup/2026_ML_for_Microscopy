"""Non-destructive feature inspection on the saved reference grid."""
import numpy as np

def statistics(f,feature):
    x,y,r=feature
    ox,oy=f['origin_px']
    pitch=int(f['pitch_px'])
    shear=f['max_shear']
    j,i=np.ogrid[:shear.shape[0],:shear.shape[1]]
    near=(ox+i*pitch-x)**2+(oy+j*pitch-y)**2<=r*r
    result=dict(feature_shear='',feature_raw='',feature_conf='',feature_jump='',feature_count=0)
    valid=near&f['valid']
    raw=near&f['strain_valid']&~f['warning_gauge']
    screened=near&f['reliable']
    result['feature_count']=int(screened.sum())
    if valid.any():
        result['feature_jump']=float(f['jump'][valid].max())
    if raw.sum()>=5:
        result['feature_conf']=float(f['strain_confidence'][raw].mean())
        result['feature_raw']=float(np.percentile(shear[raw],95))
    if screened.sum()>=5:
        result['feature_shear']=float(np.percentile(shear[screened],95))
    return result

def archived(row,feature):
    from pathlib import Path
    name=row.get('archive','')
    if not name or Path(name).name!=name or name=='reference.npz' or not name.endswith('.npz'):
        return {}
    with np.load(row['folder']/name,allow_pickle=False) as f:
        return statistics(f,feature)

def viewport(shape):
    h,w=shape
    ratio=min(1.,594/w,386/h)
    a,b=max(1,round(w*ratio)),max(1,round(h*ratio))
    return 22+(594-a)//2,127+(386-b)//2,a,b

def locate(px,py,shape,origin):
    x,y,w,h=viewport(shape)
    if x<=px<x+w and y<=py<y+h:
        return int(origin[0])+int((px-x)*shape[1]/w),int(origin[1])+int((py-y)*shape[0]/h)

