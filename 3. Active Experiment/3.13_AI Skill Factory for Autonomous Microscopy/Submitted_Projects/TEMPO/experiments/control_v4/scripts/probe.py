"""Controlled simulator-only repeated measurements. Grading the prefix is separate."""
from observe import ev,np,json,Path,time
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
ctl=ev.load_skills(Path('candidates/height/E2'))['eucentric_height']
m=ev.connect(7536)
params,truth=ev.prepare(m,'eucentric_height',6)
st=m.specimen.stage
mag=m.optics.magnification
focus=m.optics.focusing.tem
p=st.position
old,bright,df=mag.value,m.optics.intensity,focus.defocus
rows=[]
try:
    mag.value=min(mag.available_values,key=lambda v:abs(v.nominal-20000))
    m.optics.intensity=.63
    design=[(.004,0),(.006,-8),(.004,8),(.006,0),(.004,-8),(.006,8)]
    for i,(t,d) in enumerate(design+design[::-1]):
        start=time.perf_counter()
        focus.defocus=float(d*1e-6)
        angles=[];ims=[]
        for a in [-t,t]:
            st.absolute_move(StagePosition(a=a))
            angles.append(st.position.a)
            im=m.acquisition.acquire_camera_image(CameraType.BM_CETA,1024,1.)
            ims.append(im.data)
        px=im.metadata.binary_result.pixel_size.x*1e9
        span=np.sin(angles[1])-np.sin(angles[0])
        shift,peak,q,ratio=ctl.align(*ims)
        estimate,reason=ctl.infer(shift,span,px,q,ratio)
        rows.append(dict(repeat=i//6+1,initial_um=truth['start_um'],tilt_rad=t,defocus_um=d,actual_rad=angles,sine_span=span,
            shape=list(ims[0].shape),px_nm=px,peak=peak,q=q,ratio=ratio,shift_rc=shift.tolist(),estimate=estimate,rejection=reason,
            implied_residual_um=None if not estimate else truth['start_um']+estimate[0]/1000,
            acquisitions=2,moves=2,seconds=time.perf_counter()-start))
        print(i,t,d,q,reason)
finally:
    st.absolute_move(StagePosition(a=p.a))
    mag.value=old
    m.optics.intensity=bright
    focus.defocus=df
Path('results/contrast_probe.json').write_text(json.dumps(rows,indent=2))
