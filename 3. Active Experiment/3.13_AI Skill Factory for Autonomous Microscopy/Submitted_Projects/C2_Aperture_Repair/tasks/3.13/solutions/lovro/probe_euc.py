import importlib.util, math, sys
from tw import *
spec = importlib.util.spec_from_file_location("eu", "skills/eucentric_height.py"); eu = importlib.util.module_from_spec(spec); spec.loader.exec_module(eu)
m = connect()
bench.prepare(m, "eucentric_height", 21)
st = m.specimen.stage; f = m.optics.focusing.tem; df0 = f.defocus
def set_err(e_um):
    e_now = metrics(m)["eucentricZ_um"]
    st.absolute_move(StagePosition(z=st.position.z + (e_um - e_now) * 1e-6))
    return metrics(m)["eucentricZ_um"]
for err in [float(x) for x in sys.argv[1].split(",")]:
    e = set_err(err)
    eu._set_mag(m, 21500); print("spread", eu._illuminate(m))
    for mag in (11500, 21500):
        eu._set_mag(m, mag)
        for dfo in (-30e-6, 0, 30e-6):
            f.defocus = df0 + dfo
            w, q = eu._walk(m, 1.0)
            print("err %6.1f mag %6d df %4.0f  walk %6.0f expect %6.0f  q %.3f" % (e, mag, dfo*1e6, np.linalg.norm(w)*1e9, abs(e)*1e3*math.sin(math.radians(1)), q), flush=True)
    f.defocus = df0
