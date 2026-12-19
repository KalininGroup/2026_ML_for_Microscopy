"""Runs the challenge's scoring test with our agent: python run_test.py --guis sem --seed 11 --show
Every option of mlm3.gui_agent works here: --guis sem tem200 tem300, --seed N, --level 1|2, --layout random|jeol|zeiss..., --show
Every run starts its own simulators, so two runs at the same time do not disturb each other (they are only slower)."""
import os, subprocess, sys
from pathlib import Path

H = Path(__file__).resolve().parent
env = dict(os.environ, PYTHONPATH=str(H / "MLM3_Challenges"), EDMORE=str(H / "EDMORE"), TEM_TWIN_WAVE_CACHE="1",
           PLAYWRIGHT_BROWSERS_PATH=str(H / ".browsers"), PYTHONUTF8="1")
if sys.platform == "linux" and (Path(sys.base_prefix) / "conda-meta").exists():  # the libraries that install.py added
    env["LD_LIBRARY_PATH"] = os.pathsep.join([f"{sys.base_prefix}/lib", env.get("LD_LIBRARY_PATH", "")]).strip(os.pathsep)
    if not Path("/etc/fonts/fonts.conf").exists():  # a system without fonts: the browser would close at once
        env.setdefault("FONTCONFIG_PATH", f"{sys.base_prefix}/etc/fonts")
py = H / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if not py.exists():
    sys.exit("Run  python install.py  first.")
sys.exit(subprocess.call([str(py), "banco.py", "my_agent.py", *sys.argv[1:]], cwd=H / "agente", env=env))
