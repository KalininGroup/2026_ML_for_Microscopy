"""NeXus binary mask editing. Never modify the uploaded file."""
import io, base64, hashlib
from pathlib import Path
import numpy as np
import h5py
from PIL import Image
from .webio import decode

ROOT='entry1/measurement/event2'
MASK=ROOT+'/image1/image_2d/real'

def read_field(blob):
    image=decode(blob,'.nxs')
    with h5py.File(io.BytesIO(blob),'r') as f:
        exists=f.get(ROOT,getlink=True) is not None
    mask=decode(blob,'.nxs',True) if exists else np.zeros_like(image)
    if mask.shape!=image.shape: raise ValueError('event2 dimensions differ from event1.')
    return image,mask,exists

def write_copy(blob,mask):
    image,old,exists=read_field(blob)
    if mask.shape!=image.shape or not np.isin(mask,[0,1]).all(): raise ValueError('Invalid mask')
    buf=io.BytesIO(blob)
    with h5py.File(buf,'r+') as f:
        if exists:
            for path in (ROOT,ROOT+'/image1',ROOT+'/image1/image_2d',MASK):
                if h5py.h5o.get_info(f[path].id).rc!=1: raise ValueError('Shared event2 objects cannot be edited safely.')
            d=f[MASK]
            d[...] = mask.astype(d.dtype)*max(1,int(d[()].max()))
        else:
            f.create_dataset(MASK,data=mask.astype('uint8'),compression='gzip')
    out=buf.getvalue()
    if not np.array_equal(decode(out,'.nxs',True),mask): raise ValueError('Mask verification failed')
    with h5py.File(io.BytesIO(blob),'r') as a,h5py.File(io.BytesIO(out),'r') as b:
        p=MASK.replace('event2','event1')
        if not np.array_equal(a[p][()],b[p][()]): raise ValueError('Original image changed')
    return out

def png(x):
    buf=io.BytesIO()
    Image.fromarray(x).save(buf,'PNG',compress_level=1)
    return base64.b64encode(buf.getvalue()).decode()

def show_editor():
    import streamlit as st
    import streamlit.components.v1 as components
    st.subheader('Annotate · Basal lamina')
    st.caption('Authorized, de-identified NeXus files only. The server processes your file. Download before switching workspaces. The copy retains original metadata.')
    f=st.file_uploader('Original or annotated NeXus',type=['nxs'])
    if not f:return
    blob=f.getvalue()
    img,m,exists=read_field(blob)
    st.caption(('Editing event2' if exists else 'New binary event2')+' · Brush size in native pixels · Touch to pan, pen to draw. Enable finger drawing if needed.')
    key=hashlib.sha256(blob).hexdigest()
    editor=components.declare_component('lamina_pen',path=str(Path(__file__).with_name('pen')))
    value=editor(image=png(img),mask=png(m*255),case=key,key='pen'+key)
    if value and value.get('case')==key:
        data=base64.b64decode(value['png'],validate=True)
        with Image.open(io.BytesIO(data)) as im:
            if im.size!=img.shape[::-1] or im.format!='PNG': raise ValueError('Bad canvas size')
            edited=(np.asarray(im.convert('L'))>=128).astype('uint8')
        out=write_copy(blob,edited)
        st.success(f"Snapshot {value['stamp']} · {edited.sum():,} positive pixels. Prepare again after further edits.")
        st.download_button('Download prepared .nxs',out,Path(f.name).stem+'_annotated.nxs',on_click='ignore')
