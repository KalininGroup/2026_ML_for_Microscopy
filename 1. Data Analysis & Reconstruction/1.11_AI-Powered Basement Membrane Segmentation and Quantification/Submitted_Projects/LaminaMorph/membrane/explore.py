import streamlit as st
from .webio import decode
from .spatial import resize,overlay,register,propagate
import numpy as np, cv2 as cv, io,zipfile,re,json
from pathlib import Path
from PIL import Image

def upload(title,many=False,mask=False,optional=False):
    items=st.file_uploader(title,type=['png','tif','tiff','nxs'],accept_multiple_files=many)
    if not items:
        if optional:return None
        st.stop()
    if not many:items=[items]
    if len(items)>16 or sum(i.size for i in items)>400*1024**2:raise ValueError('Limit 16 files / 400 MiB')
    result=[]
    for f in sorted(items,key=lambda f:re.sub(r'\d+',lambda a:a.group().zfill(12),f.name.lower())):
        ext=Path(f.name).suffix.lower()
        if many and ext in ['.tif','.tiff']:
            im=Image.open(io.BytesIO(f.getvalue()))
            for i in range(im.n_frames):
                if len(result)>=16:raise ValueError('Limit 16 planes')
                im.seek(i)
                if im.width*im.height>20000000:raise ValueError('20 MP maximum')
                buf=io.BytesIO();im.save(buf,format='TIFF')
                a=decode(buf.getvalue(),ext)
                result.append((f'{f.name} [{i+1}]',resize(a,1280),a.shape))
        else:
            a=decode(f.getvalue(),ext,mask)
            result.append((f.name,resize(a,1280,mask) if many else a,a.shape))
    if len(result)>16:raise ValueError('Limit 16 planes')
    return result if many else result[0][1]
def png(a):return cv.imencode('.png',a)[1].tobytes()
def show(view):
    st.subheader(view)
    if view=='2D viewer':
        a=upload('Clean original · event1')
        m=upload('Optional binary mask · event2 for NXS',mask=True,optional=True)
        if m is None:st.image(a);return
        if a.shape!=m.shape:raise ValueError('Shape mismatch')
        alpha=st.slider('Mask opacity',0.,1.,.65)
        l,r=st.columns(2);l.image(a,caption='Original');r.image(overlay(a,m,alpha),caption='Overlay')
        st.download_button('Save overlay',png(overlay(a,m,alpha)[:,:,::-1]),'overlay.png')
        return
    stack=view=='Serial sections · 3D'
    st.caption('Select 2–16 images or a multipage TIFF. Natural filename order. Working previews up to 1280 px per side. Use native images for measurements.')
    demo=st.checkbox('Try synthetic fields',value=False)
    if demo:
        a=cv.GaussianBlur(np.random.default_rng(42).integers(0,256,(768,768),dtype=np.uint8),(9,9),1.6)
        seed=np.zeros_like(a);cv.ellipse(seed,(370,390),(210,110),20,0,360,1,13)
        a[seed>0]//=2
        items=[(f'Plane {i+1}',np.roll(a,6*i,axis=1),a.shape) for i in range(5)]
        if not stack:items[1]=('Zoom',cv.resize(a[130:610,150:630],(768,768)),a.shape)
    else:items=upload('Images in sequence',True)
    if len(items)<2:raise ValueError('Select at least two planes')
    names,imgs,shapes=zip(*items)
    st.write(' → '.join(names))
    ref=st.selectbox('Annotated plane' if stack else 'Reference field',range(len(imgs)),format_func=lambda i:names[i])
    if not stack:
        st.caption('Choose a wide field. Registration estimates similarity transforms with SIFT and RANSAC. Check alignment before interpreting overlaps.')
        key=(tuple(names),tuple(hash(a.tobytes()) for a in imgs),ref)
        if st.button('Register fields',type='primary'):st.session_state.reg=(key,register(imgs,ref))
        if st.session_state.get('reg',(None,))[0]!=key:return
        a,count,poses,log=st.session_state.reg[1]
        missing=[names[i] for i in range(len(imgs)) if i not in poses]
        if missing:st.warning('Unconnected · '+', '.join(missing))
        i=st.selectbox('Inspect field',list(poses),format_func=lambda i:names[i])
        b=cv.warpPerspective(imgs[i],poses[i],a.shape[::-1])
        rgb=cv.cvtColor(a,cv.COLOR_GRAY2RGB)
        q=(b>0)&(count>1);rgb[:,:,1][q]=b[q]
        left,right=st.columns(2);left.image(a,caption='Mosaic');right.image(rgb,caption='Selected field in green over mosaic')
        st.dataframe(log)
        st.download_button('Mosaic',png(a),'mosaic.png')
        st.download_button('Transforms',json.dumps([dict(file=names[k],native_hw=shapes[k],preview_hw=imgs[k].shape,preview_to_mosaic=h.tolist()) for k,h in poses.items()]),'transforms.json')
        return
    if len(set(shapes))!=1:raise ValueError('Series requires matching native dimensions and magnification')
    m=np.roll(seed,6*ref,axis=1) if demo else upload('Optional single annotation · matching native plane',mask=True,optional=True)
    if m is not None and m.shape!=shapes[ref]:raise ValueError('Mask dimensions differ')
    j=st.slider('Inspect plane',1,len(imgs),ref+1)-1
    st.image(imgs[j],caption=names[j],width=560)
    if m is not None and st.checkbox('Propagate mask in both directions',value=demo):
        key=(tuple(hash(a.tobytes()) for a in imgs),ref,hash(m.tobytes()))
        if st.session_state.get('flow',(None,))[0]!=key:
            st.session_state.flow=(key,propagate(imgs,resize(m,1280,True),ref))
        masks,valid=st.session_state.flow[1]
        st.warning('Exploratory proposals only. Check each plane. Propagation errors can accumulate.')
        l,r=st.columns(2);l.image(overlay(imgs[j],masks[j]),caption='Reference' if j==ref else 'Proposal');r.image(valid[j]*255,caption='Valid coverage · white')
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:
            z.writestr('metadata.json',json.dumps(dict(files=names,reference=ref+1,native_hw=shapes[0],working_hw=imgs[0].shape)))
            for i in range(len(imgs)):
                for tag,arr in [('valid',valid),('reference' if i==ref else 'proposal',masks)]:z.writestr(f'{tag}_{i+1:03}.png',png(arr[i]*255))
        st.download_button('Working masks and validity',buf.getvalue(),'proposals.zip')
    else:masks=None
    import plotly.graph_objects as go
    fig=go.Figure()
    for i,a in enumerate(imgs):
        if masks is not None:
            y,x=np.where(masks[i]);step=max(1,len(x)//4500)
            fig.add_scatter3d(x=x[::step],y=y[::step],z=np.full(len(x[::step]),i+1),mode='markers',marker=dict(size=2,color='#ffad47' if i==ref else '#00b5aa'),name=names[i])
        else:
            b=a[::12,::12]
            fig.add_surface(z=np.full(b.shape,i+1),surfacecolor=b,colorscale='Gray',showscale=False,opacity=.42,name=names[i])
    fig.update_layout(scene=dict(yaxis_autorange='reversed',zaxis_title='Section index',aspectratio=dict(x=1,y=1,z=.45)),height=540)
    st.caption('Ordered 3D preview · Z is ordinal. No physical volume or 3D registration implied.')
    st.plotly_chart(fig)
