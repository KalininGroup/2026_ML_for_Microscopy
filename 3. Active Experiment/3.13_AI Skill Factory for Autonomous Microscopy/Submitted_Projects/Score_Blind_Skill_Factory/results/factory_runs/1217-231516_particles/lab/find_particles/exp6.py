"""像のメタデータ・ステージ API に、実位置の手がかり（読み値と違う値）がないか調べる。"""
import json, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType

sk = bench()


def dump(o, name, depth=0, seen=None):
    seen = seen if seen is not None else set()
    if depth > 4 or id(o) in seen:
        return
    seen.add(id(o))
    if isinstance(o, (int, float, str, bool, type(None))):
        print("  " * depth + "%s = %r" % (name, o))
        return
    if isinstance(o, (list, tuple)):
        print("  " * depth + "%s = %r" % (name, o if len(str(o)) < 200 else str(o)[:200]))
        return
    if isinstance(o, np.ndarray):
        print("  " * depth + "%s = ndarray %s" % (name, o.shape))
        return
    print("  " * depth + "%s: %s" % (name, type(o).__name__))
    for a in dir(o):
        if a.startswith("_"):
            continue
        try:
            v = getattr(o, a)
        except Exception as e:
            continue
        if callable(v):
            continue
        dump(v, a, depth + 1, seen)


with twin(slot=17) as port:
    m = sk.connect(port)
    cfg = sk._cfg(m)
    params, truth = sk.prepare(m, "find_particles", 7)
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 64, 0.05)
    C = json.loads(cfg.get_value("twin.mtruth"))["last"]["centre_nm"]
    p = m.specimen.stage.position
    print("TRUE centre", C, "reading", p.x * 1e9, p.y * 1e9)
    dump(img.metadata, "metadata")
    print("---- stage")
    st = m.specimen.stage
    print([a for a in dir(st) if not a.startswith("_")])
    dump(st.position, "position")
    for a in ("limits", "holder_type", "is_moving", "is_holder_inserted", "state", "status"):
        try:
            print(a, getattr(st, a))
        except Exception as e:
            print(a, "err", repr(e)[:80])
    print("---- image-shift / beam shift")
    for a in ("image_shift", "beam_shift"):
        try:
            print(a, getattr(m.optics.deflectors, a))
        except Exception as e:
            print(a, "err", repr(e)[:80])
