"""One-time setup: python install.py   (Python 3.12 and git needed; downloads about 1 GB into this folder only)

Clones the challenge test and the simulators at the versions we tested, makes a private Python environment (.venv)
and downloads the browser that the test uses (.browsers)."""
import os, shutil, subprocess, sys, time, venv
from pathlib import Path

H = Path(__file__).resolve().parent
REPOS = {"MLM3_Challenges": ("https://github.com/christophys/MLM3_Challenges", "7043f1dde98d5efa0c4d75bc4a541c51acc56750"),
         "EDMORE": ("https://github.com/ben-mengz/EDMORE", "82263a15a1d7be477c970e7fa24680b154ec2aea")}
# What the browser needs on a Linux server where we cannot install system packages (conda-forge names)
LINUX_LIBS = """libgcc nss nspr at-spi2-atk at-spi2-core atk-1.0 libcups libxkbcommon xorg-libxcomposite xorg-libxdamage
xorg-libxfixes xorg-libxrandr xorg-libxext xorg-libx11 libxcb alsa-lib dbus expat libglib pango cairo libgbm libgl libegl libdrm
fontconfig""".split()


def run(*a, **k):
    print(">", *a, flush=True)
    subprocess.run([str(x) for x in a], check=True, **k)


def retry(*a, **k):
    """The same, for downloads: tries up to 4 times, because a slow or unstable connection can cut them."""
    for i in range(4):
        try:
            return run(*a, **k)
        except subprocess.CalledProcessError:
            if i == 3:
                sys.exit("\nThe download failed 4 times. Check the connection and run  python install.py  again: it continues where it stopped.")
            print(f"\nThat did not work, trying again in {5 * (i + 1)} s...", flush=True)
            time.sleep(5 * (i + 1))


def get(d, url, commit):
    """Only the files of that one version, without the history (smaller and faster than a full clone)."""
    if (d / ".git").exists():
        head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True)
        if head.stdout.strip() == commit:
            return
    run("git", "init", "-q", d)
    retry("git", "-C", d, "fetch", "-q", "--depth", "1", url, commit)
    run("git", "-C", d, "checkout", "-q", commit)


def main():
    if sys.version_info[:2] != (3, 12):
        sys.exit(f"Please run this with Python 3.12 (this is {sys.version.split()[0]}).")
    for name, (url, commit) in REPOS.items():
        get(H / name, url, commit)
    browser_env = dict(os.environ, PLAYWRIGHT_BROWSERS_PATH=str(H / ".browsers"))
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if sys.platform == "linux" and conda and (Path(sys.prefix) / "conda-meta").exists():
        retry(conda, "install", "-y", "-q", "--prefix", sys.prefix, "-c", "conda-forge", "python=3.12", *LINUX_LIBS)
        browser_env["LD_LIBRARY_PATH"] = os.pathsep.join([f"{sys.prefix}/lib", os.environ.get("LD_LIBRARY_PATH", "")]).strip(os.pathsep)
    py = H / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        venv.create(H / ".venv", with_pip=True)
    wheels = sorted((H / "EDMORE/vendor/talos-twin/wheels").glob("*-none-any.whl"))
    retry(py, "-m", "pip", "install", "-r", H / "requirements.txt", *wheels)
    retry(py, "-m", "playwright", "install", "chromium", env=browser_env)
    print("\nReady. Try:  python run_test.py --guis sem --show   (without --show on a server that has no screen)")


if __name__ == "__main__":
    main()
