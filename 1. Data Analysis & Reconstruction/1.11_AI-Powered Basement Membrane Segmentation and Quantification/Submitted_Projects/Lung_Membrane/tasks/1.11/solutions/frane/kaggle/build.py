"""Pack the 1.11 code into ONE private Kaggle script kernel that runs training jobs on both T4s.
Usage: python3 bm111/kaggle/build.py <kernel-slug> "<job>" "<job>" ...   (job = train.py arguments; prefix "FINAL " runs final.py; "--cv <name>" as last argument adds finalize.py)
Then: .venv-kaggle/bin/kaggle kernels push -p bm111/kaggle/<slug> --accelerator NvidiaTeslaT4
Only F1's own files are packed (no other team code); the CC BY 4.0 images are fetched from NOMAD by the kernel."""
import base64, io, json, os, sys, zipfile; from pathlib import Path
R = Path(__file__).resolve().parents[2]; slug, jobs = sys.argv[1], sys.argv[2:]; cv, user = "", "frane1004"
if jobs[-1].startswith("--cv"): cv = jobs.pop().split()[1]
b = io.BytesIO(); z = zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED)
for f in ["nomad_listing.txt"] + [f"bm111/{n}" for n in ("common.py", "train.py", "prep.py", "download.py", "pairs.json", "overlap_verified.json", "final.py", "final_io.py", "finalize.py", "morph.py")]: z.write(R / f, f)
z.close(); d = R / "bm111/kaggle" / slug; d.mkdir(exist_ok=True)
(d / "run.py").write_text(f'''import base64, io, os, queue, shutil, subprocess, sys, threading, time, zipfile
T0 = time.time(); ENV = "{os.environ.get("KENV", "")}"; W = "/kaggle/tmp/bio-seg"; os.makedirs(W, exist_ok=True); OUT = "/kaggle/working"
zipfile.ZipFile(io.BytesIO(base64.b64decode("{base64.b64encode(b.getvalue()).decode()}"))).extractall(W)
sh = lambda c, **k: subprocess.run(c, shell=True, check=True, cwd=W, **k)
sh("pip install -q -U timm segmentation-models-pytorch 'scikit-image>=0.26' skan tifffile imagecodecs h5py 2>&1 | tail -2; nvidia-smi -L")
sh("python bm111/download.py | tail -3; mkdir -p bm111/cache; python bm111/prep.py 2>/dev/null | tail -1"); print("data ready", round(time.time() - T0), "s", flush=True)
import torch; n = max(torch.cuda.device_count(), 1); Q = queue.Queue(); [Q.put(j) for j in {jobs!r}]
def work(g):
    while True:
        try: j = Q.get_nowait()
        except queue.Empty: return
        name = j.split("--name ")[1].split()[0]; t = time.time()
        r = subprocess.run(f"CUDA_VISIBLE_DEVICES={{g}} {{ENV}} python -u bm111/{{'final.py' if j.startswith('FINAL ') else 'train.py'}} {{j.removeprefix('FINAL ')}} > {{OUT}}/{{name}}.log 2>&1", shell=True, cwd=W)
        print("gpu", g, name, "exit", r.returncode, round(time.time() - t), "s", flush=True); print(subprocess.run(f"tail -3 {{OUT}}/{{name}}.log", shell=True, capture_output=True, text=True).stdout, flush=True)
        for s in ("", "_teacher"):
            for p in (f"bm111/out/{{name}}{{s}}.json", f"bm111/cache/prob_{{name}}{{s}}.npz"):
                if os.path.exists(f"{{W}}/{{p}}"): shutil.copy(f"{{W}}/{{p}}", OUT)
T = [threading.Thread(target=work, args=(g,)) for g in range(n)]; [t.start() for t in T]; [t.join() for t in T]; 
if "{cv}": sh("python -u bm111/finalize.py --cv {cv} --out " + OUT + "/final 2>&1 | tee " + OUT + "/finalize.log | tail -80")
print("ALL DONE", round(time.time() - T0), "s")
''')
json.dump(dict(id=f"{user}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[]), open(d / "kernel-metadata.json", "w"), indent=1)
print("built", d)
