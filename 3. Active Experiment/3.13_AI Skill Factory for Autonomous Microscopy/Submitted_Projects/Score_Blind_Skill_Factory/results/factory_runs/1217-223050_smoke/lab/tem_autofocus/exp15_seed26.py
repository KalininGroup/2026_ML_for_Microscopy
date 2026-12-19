import sys, json, time, importlib.util, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
spec = importlib.util.spec_from_file_location("sk_try1", "results/factory_runs/1217-223050_smoke/round1/tem_autofocus/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
TARGET = int(sys.argv[1])
with twin(slot=11) as port:
    m = sk.connect(port)
    st = m.specimen.stage
    for seed in range(1, TARGET + 1):
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        if seed < TARGET:
            mod.run(m, **params)
            continue
        def look(tag):
            a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2).data.astype(float)
            p = st.position
            c = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]["centre_nm"]
            print("%-12s stage (%.0f,%.0f) centre (%.0f,%.0f) off (%.0f,%.0f)  structured=%s cv=%.4f" % (
                tag, p.x * 1e9, p.y * 1e9, c[0], c[1], c[0] - p.x * 1e9, c[1] - p.y * 1e9, mod._structured(a), a.std() / a.mean()), flush=True)
        look("start")
        moved = np.zeros(2)
        for (r, k) in [(r, k) for r in mod._RINGS for k in range(6)]:
            cx, cy = r * np.cos(k * np.pi / 3), r * np.sin(k * np.pi / 3)
            step = np.array([cx, cy]) - moved
            st.relative_move(StagePosition(x=float(step[0]), y=float(step[1])))
            moved = np.array([cx, cy])
            look("r=%.1f k=%d" % (r * 1e6, k))
