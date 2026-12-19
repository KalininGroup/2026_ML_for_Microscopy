"""Run beam_md.py on a Modal GPU (the large sheet: the movie's full field of view, 2560 atoms, ~20 Si).
Needs an authenticated Modal CLI (the user runs `modal token new` in their own terminal).
  modal run modal_beam_md.py --seeds 0 --rep 4 --nsi 20 --nframes 50 --calc mace_ft        (full field, 2560 atoms)
  modal run modal_beam_md.py --seeds 1,2,3,4 --rep 2 --nsi 5 --nframes 50 --calc mace_ft   (4 x 4.3 nm, 640 atoms)
  modal run --detach modal_beam_md.py --seeds 1 --start models/film_start.extxyz           (start = the movie's first frame)
With --start the run does not use --rep/--nsi; the tag is v2_film. Files are also copied every minute to the Modal volume
mh3-beam-md-out, so a detached or interrupted run keeps its frames:  modal volume get mh3-beam-md-out / beam_md_out
Outputs land in ff22/ as beam_md_<tag>_s<seed>.extxyz/.json. GPU A10G per seed, seeds in parallel; the 7 h timeout caps each seed (≈ $1.1 per GPU-hour)."""
import os, modal
HERE = os.path.dirname(os.path.abspath(__file__))
FT_MODEL = os.path.join(HERE, "handoff_models", "mh3_ft_v2.model")
image = (modal.Image.debian_slim(python_version="3.11").pip_install("mace-torch==0.3.16", "ase==3.23.0", "numpy<2.3")
         .add_local_file(os.path.join(HERE, "beam_md.py"), "/root/beam_md.py")
         .add_local_file(os.path.join(HERE, "mf.py"), "/root/mf.py")
         .add_local_file(os.path.join(HERE, "models", "pristine.extxyz"), "/root/models/pristine.extxyz"))
if os.path.exists(FT_MODEL): image = image.add_local_file(FT_MODEL, "/root/mh3_ft_v2.model")
FILM = os.path.join(HERE, "models", "film_start.extxyz")
if os.path.exists(FILM): image = image.add_local_file(FILM, "/root/models/film_start.extxyz")
app = modal.App("mh3-beam-md", image=image)
vol = modal.Volume.from_name("mh3-beam-md-out", create_if_missing=True)

@app.function(gpu="A10G", timeout=7 * 3600, volumes={"/out": vol})
def run(seed: int, rep: int, nsi: int, nframes: int, calc: str, start: str = ""):
    import subprocess, glob, shutil, time
    v2 = "v2" if calc == "mace_ft" else "mace"
    env = dict(os.environ, CALC=calc, DEVICE="cuda", REP=str(rep), NSI=str(nsi), NFRAMES=str(nframes),
               TAG=f"{v2}_film" if start else f"{v2}_rep{rep}", MACE_MODEL="/root/mh3_ft_v2.model")
    if start: env["START"] = start
    def save():
        for f in glob.glob("/root/beam_md_*"): shutil.copy(f, "/out/")
        vol.commit()
    p = subprocess.Popen(["python", "-u", "beam_md.py", str(seed)], cwd="/root", env=env)
    while p.poll() is None: time.sleep(60); save()
    save()
    if p.returncode: raise RuntimeError(f"beam_md.py exited with {p.returncode}")
    return {os.path.basename(f): open(f, "rb").read() for f in glob.glob("/root/beam_md_*")}

@app.local_entrypoint()
def main(seeds: str = "0", rep: int = 4, nsi: int = 20, nframes: int = 50, calc: str = "mace_ft", start: str = ""):
    """seeds: comma list, e.g. "0,1,2"; every seed runs on its own GPU in parallel (different Si sites and impacts)."""
    sl = [int(x) for x in seeds.split(",")]
    for out in run.starmap([(sd, rep, nsi, nframes, calc, start) for sd in sl], return_exceptions=True):
        if isinstance(out, Exception): print("a seed failed:", out); continue
        for name, data in out.items():
            open(os.path.join(HERE, name), "wb").write(data); print("wrote", name, len(data) // 1024, "kB")
