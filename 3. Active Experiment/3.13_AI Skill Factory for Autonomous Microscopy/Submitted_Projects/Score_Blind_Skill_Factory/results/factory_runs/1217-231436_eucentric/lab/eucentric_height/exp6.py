import math, time, sys, importlib.util, json
import numpy as np
sys.path.insert(0, "results/factory_runs/1217-231436_eucentric/lab/eucentric_height")
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import StagePosition

SK = "results/factory_runs/1217-231436_eucentric/round1/eucentric_height/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SK)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
sk = bench()
SEEDS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [228, 121, 220, 7, 55, 301]
DO_SCAN = (len(sys.argv) <= 2) or sys.argv[2] != "noscan"

with twin(slot=13) as port:
    m = sk.connect(port)
    if DO_SCAN:
        params, truth = sk.prepare(m, "eucentric_height", 121)
        e0 = sk.metrics(m)["eucentricZ_um"]
        print("seed121 e0", e0, "df0", m.optics.focusing.tem.defocus, flush=True)
        S._tilt(m, 0.0)
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / 28500)))
        m.optics.intensity = 0.25
        for e_t, dfs in ((0.0, (0, 2, 5, 10, 20, -5, -10, -20, 50, 100)), (10.0, (10, -10, 20))):
            m.specimen.stage.absolute_move(StagePosition(z=(e_t - e0) * 1e-6))
            e = sk.metrics(m)["eucentricZ_um"]
            for dfu in dfs:
                try:
                    S._set_df(m, dfu)
                except Exception as ex:
                    print("df set error", dfu, str(ex)[:100]); continue
                st = {"next_neg": True, "u": None, "expo": 0.2}
                r = S._measure(m, st, 1.0)
                eest = S._e_of(r, st)
                print("e=%6.2f df=%5d  S=(%7.2f,%7.2f) psr=%6.1f e_est=%7.3f  metric defocus_nm=%.0f" % (
                    e, dfu, r["S"][0], r["S"][1], r["psr"], eest if eest is not None else float('nan'),
                    sk.metrics(m)["defocus_nm"]), flush=True)
        S._set_df(m, 0.0)
        S._tilt(m, 0.0)
    for seed in SEEDS:
        params, truth = sk.prepare(m, "eucentric_height", seed)
        t0 = time.time()
        res = S.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "eucentric_height", params, truth, res)
        print("SEED %d ok=%s start=%.2f end=%.3f time=%.1f  z %.1f -> %.1f" % (
            seed, ok, det["start_um"], det["end_um"], dt, res.get("z_start_um", 0), res.get("z_end_um", 0)), flush=True)
        for r in res["meas"]:
            print("    ", r)
        if "error" in res:
            print("    ERROR", res["error"])
