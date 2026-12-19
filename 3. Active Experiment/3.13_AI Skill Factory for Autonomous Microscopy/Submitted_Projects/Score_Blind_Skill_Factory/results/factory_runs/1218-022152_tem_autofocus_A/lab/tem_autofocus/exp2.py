import importlib.util, time
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("s", "results/factory_runs/1218-022152_tem_autofocus_A/loop1/tem_autofocus/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in (225, 42, 5, 6, 7, 8):
        sk.prepare(m, "tem_autofocus", seed)
        t = time.time()
        r = mod.run(m, tilt_rad=6e-3, delta_m=1000e-9)
        print(seed, round(time.time() - t, 1), sk.metrics(m)["defocus_nm"], r, flush=True)
