import json, sys, warnings
import numpy as np
from factory.twin import twin, bench

sk = bench()
warnings.simplefilter("always")
with twin(slot=21) as port:
    m = sk.connect(port)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        params, truth = sk.prepare(m, "find_particles", 363)
        print("warnings:", [str(x.message)[:120] for x in w])
    st = m.specimen.stage
    p = st.position
    print("stage after prepare", p.x, p.y, p.z, p.a, p.b)
    cfg = sk._cfg(m)
    try:
        print("calStage reply:", cfg.get_value("twin.state=" + json.dumps({"calStage": {"x": 0.0, "y": 0.0}}))[:300])
    except Exception as ex:
        print("calStage err", ex)
