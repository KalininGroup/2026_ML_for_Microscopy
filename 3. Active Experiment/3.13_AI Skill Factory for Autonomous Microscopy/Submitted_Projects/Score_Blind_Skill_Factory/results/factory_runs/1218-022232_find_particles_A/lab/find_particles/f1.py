import json, numpy as np, sys
sys.path.insert(0, "results/factory_runs/1218-022232_find_particles_A/loop1/find_particles/try3")
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import skill as S
sk = bench()
with twin(slot=23) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 403)
    print(params, truth)
    i0 = m.optics.intensity
    m.optics.intensity = i0 * 0.8
    img, px = S._snap(m)
    last = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
    print({k: (v if k != "objects" else len(v)) for k, v in last.items()})
    for k, v in last.items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            print(k, v[:2])
    keep, n = S._detect(img, px, params["size_nm"], params["aspect"])
    print(px, n, len(keep))
    print(keep[:10])
    np.save("results/factory_runs/1218-022232_find_particles_A/lab/find_particles/f1_img.npy", img)
