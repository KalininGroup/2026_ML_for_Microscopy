import sys, importlib.util, json, time
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_t1", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 175
magn = float(sys.argv[2]) if len(sys.argv) > 2 else 11000
T = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0

with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    o = m.optics
    i0 = float(o.intensity)
    mags = list(o.magnification.available_values)
    o.magnification.value = min(mags, key=lambda v: abs(v.nominal - magn))
    i1, lit, cnt = mod._spread_beam(m, i0)
    print("intensity", i1, lit, cnt)
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    print("avail", o.aperture_mechanisms.get_available())
    print("state", mech.insertion_state)
    try:
        print("apertures", [(a.type, a.diameter) if hasattr(a, "diameter") else a for a in mech.apertures])
    except Exception as ex:
        print("apertures err", ex)
    img0, px = mod._acq(m, 1024, T)
    np.save(LAB + "exp20_noap_s%d.npy" % seed, img0.astype(np.float32))
    last = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
    print("mtruth last keys", list(last.keys()))
    print({k: (v if not isinstance(v, (list, dict)) else (type(v).__name__, len(v))) for k, v in last.items()})
    json.dump(last, open(LAB + "exp20_last_s%d.json" % seed, "w"), default=float)
    print("px", px, "stage", mod._stage_xy_nm(m))
    try:
        mech.insert()
        print("state after insert", mech.insertion_state)
        try:
            print("pos", mech.position, "ap", mech.aperture)
        except Exception as ex:
            print("pos err", ex)
        print("metrics ap", {k: v for k, v in sk.metrics(m).items() if "perture" in k})
        img1, px = mod._acq(m, 1024, T)
        np.save(LAB + "exp20_ap_s%d.npy" % seed, img1.astype(np.float32))
        print("mean noap", img0.mean(), "mean ap", img1.mean())
    finally:
        try:
            mech.retract()
        except Exception as ex:
            print("retract err", ex)
        o.intensity = i0
    print("after", {k: v for k, v in sk.metrics(m).items() if "perture" in k})
