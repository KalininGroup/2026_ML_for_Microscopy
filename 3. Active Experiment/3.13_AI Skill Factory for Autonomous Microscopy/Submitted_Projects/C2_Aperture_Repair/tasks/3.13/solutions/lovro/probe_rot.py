"""Dev: image rotation and pixel size per magnification from a known stage move (calibration-off twin)."""
import importlib.util, sys
from tw import *
from skimage.registration import phase_cross_correlation
spec = importlib.util.spec_from_file_location("rc", "skills/raster_count.py"); rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
m = connect(); bench.prepare(m, "find_particles", 1)
st = m.specimen.stage
for mag in [float(x) for x in sys.argv[1].split(",")]:
    rc._set_mag(m, mag); rc._illuminate(m)
    p = st.position; a, px = rc._shot(m, 1024, 0.5)
    step = 0.08 * 1024 * px                                   # 8 % of the field along stage x
    st.absolute_move(StagePosition(x=p.x + step, y=p.y)); b, _ = rc._shot(m, 1024, 0.5)
    st.absolute_move(StagePosition(x=p.x, y=p.y))
    sh = phase_cross_correlation(a, b, upsample_factor=20)[0]  # (row, col) shift of b relative to a
    ang = np.degrees(np.arctan2(-sh[0], sh[1])) if False else np.degrees(np.arctan2(sh[0], -sh[1]))
    print(json.dumps({"mag": m.optics.magnification.value.nominal, "px_nm_1024": px * 1e9, "field_um": 1024 * px * 1e6,
                      "shift_px": sh.round(2).tolist(), "expected_px": round(step / px, 2)}), flush=True)
