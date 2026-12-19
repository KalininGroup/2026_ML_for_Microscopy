"""Runs on the machine with the twin. python bench.py skill <file> <task> <port> <seeds...> | python bench.py probe <file> <task> <port> <seed>
Prints one JSON line per seed (skill) or the script's own prints (probe). A probe gets `m` (client) and `params`; truth is never shown to it."""
import contextlib, importlib.util, io, json, os, re, sys, time, traceback; from pathlib import Path
if os.environ.get("MLM3_DIR"): sys.path.insert(0, os.environ["MLM3_DIR"])       # folder of the organisers' repository MLM3_Challenges
BAN = r"twin\.|get_value|set_value|\bimport\s+(os|sys|subprocess|socket|requests|urllib|http|shutil|importlib|ctypes)\b|from\s+(os|sys|subprocess|socket|requests|urllib|http|shutil|importlib|ctypes|tem_twin3|mlm3)\b|tem_twin3|mlm3|__import__|\beval\(|\bexec\(|\bopen\(|service\.autoscript"
mode, f, task, port = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); seeds = [int(s) for s in sys.argv[5:]]; src = Path(f).read_text()
bad = re.search(BAN, src)
if bad: print(json.dumps(dict(refused="forbidden in a skill or probe: " + bad.group(0)))); sys.exit()
try: from mlm3 import skills as S
except ModuleNotFoundError as e: sys.exit(f"{e}: set MLM3_DIR to the MLM3_Challenges folder (see README.md)")
m = S.connect(port)
for seed in seeds:
    params, truth = S.prepare(m, task, seed); t0 = time.time(); buf = io.StringIO(); err = None; out = {}
    try:
        with contextlib.redirect_stdout(buf):
            if mode == "probe": exec(compile(src, "probe", "exec"), {"m": m, "params": params, "__name__": "probe"})
            else: sp = importlib.util.spec_from_file_location("skill", f); mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod); out = mod.run(m, **params) or {}
    except Exception: err = traceback.format_exc()[-1500:]
    dt = time.time() - t0
    if mode == "probe": print(buf.getvalue()[-9000:]); print("ERROR " + err if err else "", f"\n[{dt:.1f} s]"); continue
    ok, det = S.check(m, task, params, truth, out); js = json.dumps(out, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(dict(seed=seed, ok=bool(ok), seconds=round(dt, 1), check=det, error=err, returned=js[:1200], printed=buf.getvalue()[-2500:]), default=float), flush=True)
