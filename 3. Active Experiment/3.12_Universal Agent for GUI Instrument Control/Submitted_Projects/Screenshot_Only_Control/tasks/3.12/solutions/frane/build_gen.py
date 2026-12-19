"""3.12: private Kaggle CPU kernels (no GPU quota) that run the twins and collect labelled screenshots. python3 build_gen.py <shard> [n per GUI]
Layout seeds: 300000+ (tem300), 310000+ (tem200), 320000+ (sem); never the scored 2026xx."""
import base64, json, sys; from pathlib import Path
R = Path(__file__).parent; s = int(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 60; slug = f"gui312-gen-{s}"; d = R / "kaggle" / slug; d.mkdir(parents=True, exist_ok=True)
(d / "run.py").write_text(f'''import base64, glob, os, subprocess, sys, time, zipfile
T0 = time.time(); W = "/kaggle/tmp/g"; os.makedirs(W, exist_ok=True); os.chdir(W); sh = lambda c: subprocess.run(c, shell=True, check=True)
open("collect.py", "wb").write(base64.b64decode("{base64.b64encode((R / "collect.py").read_bytes()).decode()}"))
sh("git clone -q --depth 1 https://github.com/christophys/MLM3_Challenges; git clone -q --depth 1 https://github.com/ben-mengz/EDMORE; nproc")
sh("pip install -q playwright websockets pyyaml numba h5py scikit-image EDMORE/vendor/talos-twin/wheels/*.whl 2>&1 | tail -3; python -c 'import cv2' || pip install -q opencv-python-headless; playwright install --with-deps chromium 2>&1 | tail -2")
os.environ["MLM3"] = W + "/MLM3_Challenges"; os.environ["EDMORE"] = W + "/EDMORE"
tw = subprocess.Popen([sys.executable, "-u", "collect.py", "--start", "tem300", "tem200", "sem"]); time.sleep(45)
P = [subprocess.Popen([sys.executable, "-u", "collect.py", "--gui", g, "--n", "{n}", "--first", str(f + {s} * 1000), "--out", "data", "--views", "7"]) for g, f in (("tem300", 300000), ("tem200", 310000), ("sem", 320000))]
[p.wait() for p in P]; tw.terminate()
from PIL import Image
z = zipfile.ZipFile("/kaggle/working/shard{s}.zip", "w", zipfile.ZIP_STORED); k = 0
for p in sorted(glob.glob("data/*.png")):
    j = p[:-4] + ".json"
    if os.path.exists(j): Image.open(p).save("x.jpg", quality=92); z.write("x.jpg", os.path.basename(p)[:-4] + ".jpg"); z.write(j, os.path.basename(j)); k += 1
z.close(); print("ALL DONE", k, "screens", round(time.time() - T0), "s")
''')
json.dump(dict(id=f"frane1004/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[]), open(d / "kernel-metadata.json", "w"), indent=1); print("built", d)
