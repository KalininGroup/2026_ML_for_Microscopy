import numpy as np
from .morphology import extract_features

def compare(pred,ref):
    if pred.shape!=ref.shape: raise ValueError('Mask dimensions differ')
    p,r=pred>0,ref>0
    tp,fp,fn=[int(z.sum()) for z in (p&r,p&~r,~p&r)]
    def ratio(a,b):return a/b if b else None
    return dict(Dice=ratio(2*tp,2*tp+fp+fn),IoU=ratio(tp,tp+fp+fn),
                Precision=ratio(tp,tp+fp),Recall=ratio(tp,tp+fn),TP=tp,FP=fp,FN=fn),np.stack([p&~r,p&r,~p&r],axis=-1).astype('uint8')*255

def overlay(img,rgb):
    result=np.repeat(img[:,:,None],3,axis=2)
    hit=rgb.any(axis=2)
    result[hit]=.25*result[hit]+.75*rgb[hit]
    return result

def validate(img,m,ref,scale,out,bad):
    import streamlit as st
    from PIL import Image
    import json
    scores,rgb=compare(m,ref)
    st.subheader('Prediction vs reference')
    st.caption('Pixel overlap assumes aligned images and complete annotations. Undefined ratios are blank.')
    if not bad:
        a,b=[extract_features(t,scale) for t in (m,ref)]
        for k in ('area_um2','edt_median_nm','edt_mean_nm'):
            delta=float(a[k]-b[k])
            scores['pred_minus_ref_'+k]=delta if np.isfinite(delta) else None
    st.dataframe([scores])
    over=overlay(img,rgb)
    legend='Green · match / Red · false positive / Blue · false negative'
    for tab,image in zip(st.tabs(['On original','Errors only','Original']),[over,rgb,img]):
        tab.image(image,caption=legend if image is not img else 'Original')
    Image.fromarray(over).save(out/'validation_overlay.png')
    Image.fromarray(rgb).save(out/'errors.png')
    (out/'validation.json').write_text(json.dumps(scores,indent=2))

def studio(img,m,scale):
    import streamlit as st
    from PIL import Image
    import io
    _,pts,_=extract_features(m,scale,details=True)
    st.subheader('AI Research Studio')
    if not len(pts):
        st.info('No eligible width samples.')
        return []
    x,y,_,w=pts.T
    threshold=np.percentile(w,90)
    high=w>=threshold
    rgb=np.repeat(img[:,:,None],3,axis=2)
    import cv2
    for i,j in pts[high,:2]:cv2.circle(rgb,(int(i),int(j)),max(2,min(m.shape)//500),(255,106,35),-1)
    buf=io.BytesIO()
    Image.fromarray(rgb).save(buf,'PNG')
    rows=[]
    for i,name in enumerate(['Upper left','Upper right','Lower left','Lower right']):
        z=w[((y>=m.shape[0]//2)*2+(x>=m.shape[1]//2))==i]
        row=dict(region=name,samples=len(z))
        if z.size:row.update(median_nm=float(np.median(z)),sd_nm=float(z.std()),cv=float(z.std()/z.mean()))
        rows.append(row)
    tabs=st.tabs(['Upper decile','Distribution','Regional widths'])
    with tabs[0]:
        st.image(rgb,caption=f'Orange · skeleton samples ≥ P90 ({threshold:.2f} nm). Markers enlarged.')
        st.download_button('Download map',buf.getvalue(),'P90.png',on_click='ignore')
    with tabs[1]:
        counts,bins=np.histogram(w,bins=24)
        st.bar_chart({'Width (nm)':(bins[1:]+bins[:-1])/2,'Samples':counts},x='Width (nm)',y='Samples')
    with tabs[2]:
        st.dataframe(rows)
        st.caption('Full-field width samples grouped by position. Small regions may be unstable.')
    return rows
