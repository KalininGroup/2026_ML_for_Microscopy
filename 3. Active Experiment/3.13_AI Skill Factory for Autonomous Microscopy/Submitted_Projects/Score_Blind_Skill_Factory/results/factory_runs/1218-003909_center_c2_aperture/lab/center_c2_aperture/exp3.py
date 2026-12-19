import importlib.util, json, sys, time
from factory.twin import twin, bench
from factory import guard

SK = "results/factory_runs/1218-003909_center_c2_aperture/round1/center_c2_aperture/try1/skill.py"
seeds = [int(s) for s in sys.argv[1:]] or [7, 174, 316, 215, 42]
print("guard:", guard.check(open(SK).read()))
spec = importlib.util.spec_from_file_location("skill_under_test", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
b = bench()
with twin(slot=11) as port:
    m = b.connect(port)
    for seed in seeds:
        params, truth = b.prepare(m, "center_c2_aperture", seed)
        mt0 = b.metrics(m)
        t0 = time.time()
        res = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = b.check(m, "center_c2_aperture", params, truth, res)
        mt = b.metrics(m)
        print("seed", seed, "OK" if ok else "FAIL", "start %.4f end %.4f" % (det["start"], det["end"]), "t=%.1fs" % dt,
              "frames", res.get("n_frames"))
        print("   int", res.get("intensity_lo"), res.get("intensity_hi"), "resid_est_um", res.get("residual_est_um"),
              "est_start_um", res.get("offset_est_start_um"), "reason", res.get("reason"))
        print("   J", res.get("jacobian_px_per_um"))
        print("   intensity after", m.optics.intensity, "beamShift", mt["beamShift"], "(before %.4f)" % mt0["beamShift"],
              "gunTilt", mt["gunTilt"], "c2Stig", mt["c2Stig"], "(before %.4f)" % mt0["c2Stig"])
