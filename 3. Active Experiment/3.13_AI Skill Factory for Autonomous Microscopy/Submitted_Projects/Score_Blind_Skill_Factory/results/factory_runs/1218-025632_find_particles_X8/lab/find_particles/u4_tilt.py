import json, math, sys, time
import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
seed = 209
tilts_deg = [0.0, 3.0, -3.0, 6.0]
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    st = m.specimen.stage
    p0 = st.position
    print("start stage", p0.x, p0.y, p0.z, p0.a, p0.b)
    o.magnification.value = next(v for v in o.magnification.available_values if v.nominal == 8300)
    o.intensity = 0.697
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    mech.insert()
    aps = sorted(list(mech.apertures), key=lambda s: float(s.diameter))
    mech.aperture = aps[0]
    frames = []
    for ad in tilts_deg:
        t0 = time.time()
        st.absolute_move(StagePosition(x=p0.x, y=p0.y, a=math.radians(ad)))
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, 2.4)
        a = img.data.astype(np.float32)
        frames.append(a)
        pp = st.position
        print("tilt", ad, "readback a(deg)", math.degrees(pp.a), "x,y", pp.x, pp.y, "mean %.0f" % a.mean(), "dt %.1f" % (time.time() - t0), flush=True)
    st.absolute_move(StagePosition(x=p0.x, y=p0.y, a=p0.a))
    mech.retract()
    np.save(LAB + "u4_frames_%d.npy" % seed, np.array(frames))
    print("end stage", st.position.x, st.position.y, st.position.a)
