import json, sys, time, math, pickle
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

LAB = "results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 354
out = {}
with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    cfg = sk._cfg(m)
    o = m.optics
    o.intensity = 0.657138
    st = m.specimen.stage
    p0 = st.position
    print("seed", seed, params, truth, "stage", p0.x * 1e9, p0.y * 1e9)
    recs = []
    for k, (dx, dy) in enumerate([(0, 0), (500, 0), (0, 500)]):
        st.absolute_move(StagePosition(x=p0.x + dx * 1e-9, y=p0.y + dy * 1e-9))
        p = st.position
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)
        dt = time.time() - t0
        last = json.loads(cfg.get_value("twin.mtruth"))["last"]
        print("move", dx, dy, "readback", p.x * 1e9, p.y * 1e9, "dt %.1f" % dt, "centre", last["centre_nm"], "px", last["px_nm"], "n", last["n"], "kind", last["kind"])
        objs = last["objects"]
        print(" n objects", len(objs), objs[:3] if isinstance(objs, list) else str(objs)[:300])
        recs.append(dict(move=(dx, dy), readback=(p.x * 1e9, p.y * 1e9), last=last, img=img.data.astype(np.float32),
                         pxm=float(img.metadata.binary_result.pixel_size.x) * 1e9))
    st.absolute_move(StagePosition(x=p0.x, y=p0.y))
    pickle.dump(dict(recs=recs, truth=truth, params=params), open(LAB + "e2_seed%d.pkl" % seed, "wb"))
