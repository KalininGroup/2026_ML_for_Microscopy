import sys, time, math
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

sk = bench()
seed = int(sys.argv[1])


def stat(tag, a):
    bg = ndi.gaussian_filter(a, 20)
    r = a / bg - 1
    g = ndi.gaussian_filter(r, 1.5)
    mad = 1.4826 * np.median(np.abs(g - np.median(g)))
    print("%-28s mean %.0f mad %.5f" % (tag, a.mean(), mad), flush=True)


with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    f = o.focusing.tem
    st = m.specimen.stage
    p0 = st.position
    mags = {v.nominal: v for v in o.magnification.available_values}
    o.magnification.value = mags[8300]
    o.intensity = 0.697
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    mech.insert()
    aps = sorted(list(mech.apertures), key=lambda s: float(s.diameter))
    mech.aperture = aps[0]

    def grab(tag):
        a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2).data.astype(np.float32)
        stat(tag, a)

    grab("1 first")
    grab("2 second")
    grab("3 third")
    o.intensity = 0.70
    grab("4 after intensity +0.003")
    grab("5 again")
    f.defocus = f.defocus + 1e-9
    grab("6 after defocus +1nm")
    f.defocus = f.defocus - 1e-9
    st.absolute_move(StagePosition(x=p0.x + 20e-9, y=p0.y))
    grab("7 after stage move 20nm")
    grab("8 again")
    o.magnification.value = mags[7300]
    o.magnification.value = mags[8300]
    grab("9 after mag 7300->8300")
    grab("10 again")
    mech.retract()
    mech.insert()
    grab("11 after retract+insert")
    grab("12 again")
    time.sleep(8)
    grab("13 after 8 s wait")
    grab("14 again")
    mech.retract()
    st.absolute_move(StagePosition(x=p0.x, y=p0.y))
