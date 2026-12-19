import json, sys, math
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

sk = bench()
with twin(slot=21) as port:
    m = sk.connect(port)
    for seed in (157, 89):
        params, truth = sk.prepare(m, "find_particles", seed)
        mv = m.optics.magnification.value
        print(seed, "magnification.value:", mv, "| rotation", getattr(mv, "rotation", None))
        print(" attrs", [a for a in dir(mv) if not a.startswith("_")])
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1)
        md = img.metadata
        print(" metadata attrs", [a for a in dir(md) if not a.startswith("_")])
        br = md.binary_result
        print(" binary_result attrs", [a for a in dir(br) if not a.startswith("_")])
        print(" binary_result.rotation", getattr(br, "rotation", None))
        print(" pixel_size", br.pixel_size, "| acquisition", md.acquisition if hasattr(md, "acquisition") else None)
        for a in dir(md):
            if a.startswith("_"):
                continue
            try:
                v = getattr(md, a)
                s = str(v)
                if "otat" in s or "otat" in a:
                    print("  metadata", a, s[:300])
            except Exception as ex:
                pass
        mags = list(m.optics.magnification.available_values)
        print(" rotations by mag (first 12):", [(round(v.nominal), round(math.degrees(v.rotation), 3)) for v in mags[:12]])
        print(" rotations by mag near 20k:", [(round(v.nominal), round(math.degrees(v.rotation), 3)) for v in mags if 5000 < v.nominal < 80000])
