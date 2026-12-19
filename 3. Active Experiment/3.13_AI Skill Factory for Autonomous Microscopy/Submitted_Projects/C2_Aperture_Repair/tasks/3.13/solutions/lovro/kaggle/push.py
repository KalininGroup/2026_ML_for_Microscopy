"""Push the 3.13 skill bench to Kaggle as a private notebook, check it, fetch its results.

    python push.py push   [--first-seed 100] [--seeds 3] [--tasks raster_count ...] [--slug NAME]
    python push.py status [--slug NAME]
    python push.py fetch  [--slug NAME]      # -> runs/<slug>/ (notebook output, results/*.txt)

Needs the Kaggle CLI (uv tool install kaggle --with six) and an API token in ~/.kaggle/kaggle.json or
~/.kaggle/access_token. The notebook is pushed private, with internet on (cloning + pip need it); a push starts a run."""
import argparse, json, re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def kaggle(*args, capture=False):
    r = subprocess.run(["kaggle", *args], text=True, capture_output=capture)
    if r.returncode:
        sys.exit((r.stderr or "") + (r.stdout or "") if capture else r.returncode)
    return r.stdout if capture else ""


def username():
    import os
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    out = kaggle("config", "view", capture=True)
    m = re.search(r"username:\s*(\S+)", out)
    if not m or m.group(1) in ("None", ""):
        sys.exit("no Kaggle username: export KAGGLE_USERNAME=<your kaggle username>")
    return m.group(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "status", "fetch"])
    ap.add_argument("--slug", default=None, help="kernel slug (default mlm3-313-bench-s<first-seed>)")
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tasks", nargs="*", default=[])
    a = ap.parse_args()
    slug = a.slug or f"mlm3-313-bench-s{a.first_seed}"
    kid = f"{username()}/{slug}"
    if a.cmd == "status":
        print(kaggle("kernels", "status", kid, capture=True).strip()); return
    if a.cmd == "fetch":
        out = HERE / "runs" / slug; out.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", kid, "-p", str(out)); print("->", out.relative_to(HERE)); return

    subprocess.run([sys.executable, str(HERE / "make_notebook.py")], check=True)
    nb = json.loads((HERE / "skill_bench_kaggle.ipynb").read_text())
    cfg = next(c for c in nb["cells"] if c["cell_type"] == "code" and "FIRST_SEED =" in "".join(c["source"]))
    src = "".join(cfg["source"])
    src = re.sub(r"SEEDS = \d+", f"SEEDS = {a.seeds}", src)
    src = re.sub(r"FIRST_SEED = \d+", f"FIRST_SEED = {a.first_seed}", src)
    src = re.sub(r"TASKS = \[[^\]]*\]", f"TASKS = {a.tasks!r}", src)
    cfg["source"] = src.splitlines(True)
    d = HERE / "kernel" / slug; d.mkdir(parents=True, exist_ok=True)
    (d / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": kid, "title": slug, "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, indent=1))
    kaggle("kernels", "push", "-p", str(d))
    print(f"pushed {kid}: python push.py status --slug {slug}  /  python push.py fetch --slug {slug}")


if __name__ == "__main__":
    main()
