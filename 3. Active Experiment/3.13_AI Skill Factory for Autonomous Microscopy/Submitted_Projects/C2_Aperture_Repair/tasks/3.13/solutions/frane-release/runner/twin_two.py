"""Starts the organisers' TEM simulator with less memory (twin_lowmem.py) and Fourier transforms limited to 2 threads.
EDMORE=/path/to/EDMORE python twin_two.py --headless --no-browser --port 7524"""
import importlib, os, runpy, sys; from pathlib import Path
if not os.environ.get("EDMORE"): sys.exit("set EDMORE to the folder of the EDMORE repository (see README.md)")
T = Path(os.environ["EDMORE"]).resolve() / "vendor/talos-twin"; os.chdir(T); sys.path[:0] = [str(T), str(Path(__file__).resolve().parent)]
for n in ("_duccfft", "_pocketfft"):
    try: importlib.import_module("scipy.fft.%s.helper" % n)._cpu_count = 2
    except ImportError: pass
import twin_lowmem
if __name__ == "__main__":
    twin_lowmem.patch(); sys.argv[0] = "tem_twin3"; runpy.run_module("tem_twin3", run_name="__main__", alter_sys=True)
