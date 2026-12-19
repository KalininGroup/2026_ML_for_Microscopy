import sys, importlib.util, json, time
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_try2", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 390


def stats(img, tag):
    c = mod._flat(img)
    cs = ndi.gaussian_filter(c, 1.5)
    bp = cs - ndi.gaussian_filter(c, 12)
    mad = 1.4826 * np.median(np.abs(bp - np.median(bp)))
    nneg = int((bp < -5 * mad).sum())
    print(tag, "mean", round(float(img.mean())), "mad", round(float(mad), 5), "std", round(float(bp.std()), 5),
          "min/mad", round(float(bp.min() / mad), 1), "npix<-5mad", nneg, "std/mad", round(float(bp.std() / mad), 2))


with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params)
    o = m.optics
    i0 = float(o.intensity)
    mags = list(o.magnification.available_values)
    o.magnification.value = min(mags, key=lambda v: abs(v.nominal - 11000))
    i1, lit, cnt = mod._spread_beam(m, i0)
    print("intensity", i1, lit, cnt)
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    print("avail", o.aperture_mechanisms.get_available())
    print("state", mech.insertion_state)
    try:
        print("apertures", mech.apertures)
    except Exception as ex:
        print("apertures err", ex)
    img0, px = mod._acq(m, 1024, 2.0)
    np.save(LAB + "exp10_noap.npy", img0.astype(np.float32))
    stats(img0, "no aperture")
    print({k: v for k, v in sk.metrics(m).items() if "perture" in k})
    try:
        mech.insert()
        print("state after insert", mech.insertion_state)
        try:
            print("pos", mech.position, "ap", mech.aperture)
        except Exception as ex:
            print("pos err", ex)
        print("metrics ap", {k: v for k, v in sk.metrics(m).items() if "perture" in k})
        img1, px = mod._acq(m, 1024, 2.0)
        np.save(LAB + "exp10_ap.npy", img1.astype(np.float32))
        stats(img1, "aperture in")
        print("mean ratio", img1.mean() / img0.mean())
    finally:
        try:
            mech.retract()
        except Exception as ex:
            print("retract err", ex)
        o.intensity = i0
