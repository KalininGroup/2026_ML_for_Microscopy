import sys, os, pickle, cProfile, pstats, time
from pathlib import Path
import hkgen_proc, hkgen
for f in sys.argv[1:]:
    d = pickle.loads(Path(os.environ["HK"], "data/cache", f + ".pkl").read_bytes())["desc"]
    p = cProfile.Profile(); t = time.time(); p.enable(); hkgen.generate(d); p.disable(); print("=====", f, round(time.time() - t, 1))
    import io; s = io.StringIO(); pstats.Stats(p, stream=s).sort_stats("tottime").print_stats(14); print("\n".join(s.getvalue().splitlines()[6:]))
