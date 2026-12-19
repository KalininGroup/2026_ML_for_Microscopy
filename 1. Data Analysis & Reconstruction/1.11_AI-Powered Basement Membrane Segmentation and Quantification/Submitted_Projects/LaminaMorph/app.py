from pathlib import Path
import tempfile,io,zipfile,json
import streamlit as st
import numpy as np
from membrane.webio import decode
from membrane.report import process,finish,save
st.set_page_config(page_title='LaminaMorph',layout='wide')
st.markdown('<small style="color:#00867e;letter-spacing:2px">MIC HACKATHON &nbsp; / &nbsp; 1.11 &nbsp; / &nbsp; LUNG MICROSCOPY</small>',unsafe_allow_html=True)
st.title('LaminaMorph')
st.caption('Basement membrane segmentation and 2D morphometry · Research prototype')
from membrane.explore import show
view=st.sidebar.radio("Workspace",["Morphometry","2D viewer","Multi-scale registration","Serial sections · 3D","AI Research Studio","Annotate"])
if view=="Annotate":
    from membrane.annotation import show_editor
    try: show_editor()
    except (ValueError,OSError,KeyError,TypeError) as e: st.error(str(e))
    st.stop()
research=view=="AI Research Studio"
regional=[]
if research:
    from membrane.chat_studio import chat
    chat()
    st.stop()
if view!="Morphometry" and not research:
    try:show(view)
    except (ValueError,OSError,KeyError) as e:st.error(str(e))
    st.stop()
active=Path('models/active')
directory=Path('models')/active.read_text().strip() if active.exists() else None
with st.sidebar:
    st.header('Analysis')
    mode=st.radio('Source',['Synthetic demo','Predict','Extract from annotated'])
    check=False
    mod=st.selectbox('Modality',['TEM','SEM'])
    scale=st.number_input('Calibration · nm per pixel',value=5.0 if mode=='Synthetic demo' else None,min_value=0.000001,format='%.6f')
    st.caption('Use the native XY calibration. Square pixels only.')
    from model_manager import ensure, NAMES
    st.write('Model bundle', NAMES[mod] + ' (on demand)')
    if mode == 'Predict':
        try:
            with st.spinner('Checking model weights…'):
                directory = ensure(mod)
        except Exception as exc:
            st.error(f'{mod} weights unavailable ({type(exc).__name__}). Try Synthetic demo or Extract from annotated.')
            st.stop()
    st.warning('Use only authorized, de-identified files. Analysis runs on the Streamlit host.')
def demo():
    y,x=np.indices((768,1024))
    m=(abs(y-380-130*np.sin(x/170))<11+5*np.sin(x/52))&((x<500)|(x>552))
    a=np.clip(np.random.default_rng(42).normal(158,24,x.shape)-m*80,0,255).astype('uint8')
    return a,m.astype('uint8')
def uploaded(label,mask=False):
    f=st.file_uploader(label,type=['nxs','tif','tiff','png'])
    if f is None:st.stop()
    try:return decode(f.getvalue(),Path(f.name).suffix,mask)
    except Exception as e:st.error(str(e));st.stop()
if mode=='Synthetic demo':
    st.info('Synthetic geometry · example mask supplied · no model inference')
    img,m=demo()
else:
    st.write('Upload the clean original. For NeXus the image comes from event1. Never use a TIFF with a painted annotation.')
    if mode=='Predict':
        st.subheader('Predict')
        check=st.checkbox('Validate prediction')
    original=st.file_uploader('Original image',type=['nxs','tif','tiff','png'])
    if original is None:st.stop()
    ext=Path(original.name).suffix.lower()
    try:img=decode(original.getvalue(),ext)
    except Exception as e:st.error(str(e));st.stop()
    def reference():
        if ext=='.nxs' and st.checkbox('Use event2 from this same NeXus file as reference mask'):
            try:return decode(original.getvalue(),ext,True)
            except Exception:
                st.error('No compatible binary event2. Uncheck to upload a separate mask.')
                st.stop()
        return uploaded('Reference mask · NeXus event2 or binary TIFF / PNG',True)
    if check:
        ref=reference()
        if ref.shape!=img.shape:st.error('Reference dimensions differ');st.stop()
        st.caption('Confirm the reference belongs to this field and is aligned.')
    if mode=='Extract from annotated':
        m=reference()
        if m.shape!=img.shape:st.error('Dimensions differ');st.stop()
    elif not directory or (mod=='SEM' and not (directory/'S3_decoder.pt').exists()):
        st.warning('Install the matching bundle before prediction. Mask analysis is available.');st.stop()
if mode=='Predict':
    st.warning('Experimental · '+directory.name+' · Verify all masks. Legacy E1 and S3 may reflect annotation artifacts.')
if not scale:st.info('Enter the image calibration in the sidebar.');st.stop()
if not st.button('Analyze field',type='primary'):
    st.image(img,width=520);st.stop()
method='Demo' if mode=='Synthetic demo' else 'Manual'
with st.spinner('Processing this field…'):
    if mode=='Predict':
        import torch
        from membrane.inference import segment,load_model
        torch.set_num_threads(3)
        method='S3' if mod=='SEM' else 'S1'
        m=segment(load_model(directory,method),img)
    bad=m.mean()<.0001 or m.mean()>.5
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp);rows=[];links=[]
        save(out,mod,img)
        process(out,rows,links,mod,method,scale,img,m,'QC failed' if bad else ('Experimental' if mode=='Predict' else mode))
        finish(out,rows,links)
        from membrane.studio import validate,studio
        if check:validate(img,m,ref,scale,out,bad)

        key=mod+'_'+method
        if bad:st.error('QC failed · visual review only. Measurements withheld.')
        st.caption(f'{method} · {m.sum():,} positive pixels · {100*m.mean():.5f}% foreground')
        if not bad:
            for c,(label,k) in zip(st.columns(4),[('Median width · nm','edt_median_nm'),('Length · µm','skeleton_um'),('Area · µm²','area_um2'),('Candidate gaps','candidate_gaps')]):
                c.metric(label,round(rows[0][k],2))
        left,right=st.columns(2)
        left.image(str(out/(key+('_overlay.png' if bad else '.jpg'))),caption='Overlay')
        right.image(str(out/(key+('_binary.png' if bad else '_width.jpg'))),caption='Binary mask' if bad else 'Width · 0 to ≥300 nm · pink circles mark possible gaps')
        st.dataframe(rows)
        st.caption('Width is a distance-transform estimate. Review gaps and verify segmentation before interpreting results.')
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
            for p in out.iterdir():z.write(p,p.name)
        st.download_button('Download report and masks',buf.getvalue(),'LaminaMorph.zip','application/zip',on_click='ignore')


# Optional AI-assisted research module
if "rows" in globals() and rows:
    from membrane.ai_explorer import launch

    launch({
        "rows": rows,
        "bad": bad,
        "img": img,
        "m": m,
        "scale": scale,
        "mod": mod,
        "method": method
    })
