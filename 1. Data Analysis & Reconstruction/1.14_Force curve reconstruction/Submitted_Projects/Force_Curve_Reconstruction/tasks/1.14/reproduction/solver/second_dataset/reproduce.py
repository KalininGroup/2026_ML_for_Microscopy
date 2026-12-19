# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy>=2.3,<2.6", "scipy==1.18.1"]
# ///
"""Second dataset: 12 Bruker PeakForce maps from 4TU (CC BY-NC-SA 4.0). Straight lines against two learned versions.

    uv run second_dataset/reproduce.py --download            fetch 880 MB from 4TU, then test map X0
    uv run second_dataset/reproduce.py --maps S0,S2,S5       other development maps
    uv run second_dataset/reproduce.py --maps S15,X15,X1b    the three final maps (the authors scored them once)

If you already have Surface.zip and X-AFM.zip, put them in second_dataset/work/raw_download/ and leave out --download.
Needs about 5 GB of disk in second_dataset/work/ (set AFM114_WORK to use another folder)."""
import argparse, hashlib, json, os, pathlib, pickle, subprocess, sys, time
HERE = pathlib.Path(__file__).resolve().parent
WORK = pathlib.Path(os.environ.setdefault("AFM114_WORK", str(HERE / "work"))).resolve()
BASE = "https://data.4tu.nl/file/9d5817d4-b63f-42e9-a97b-678285d6f56d/"
FILES = {"Surface.zip": ("d6db1073-a994-425f-8233-2eec98b3fa08", "c72b08de0c6e73ecb42ad5704b67ba09"),
         "X-AFM.zip": ("5267a4f1-c605-4a21-adbb-c6a37b33e3a5", "c40776bba2965818c2a922492e95a9d9")}
DEV = ["S0", "S2", "S5", "S10", "X0", "X1", "X2", "X5", "X10"]; FINAL = ["S15", "X15", "X1b"]


def prepare(download):
    raw = WORK / "raw_download"; raw.mkdir(parents=True, exist_ok=True); (WORK / "out").mkdir(exist_ok=True)
    for n, (key, md5) in FILES.items():
        p = raw / n
        if not p.exists():
            if not download: sys.exit(f"{n} is missing in {raw}. Add --download, or put the file there yourself.")
            print("downloading", n, flush=True); part = p.with_suffix(".part")
            subprocess.run(["curl", "-fL", "--progress-bar", "-o", str(part), BASE + key], check=True); part.rename(p); time.sleep(20)
        if not (WORK / "unpacked").exists() or not (WORK / "unpacked" / n[:-4]).exists():
            with open(p, "rb") as f: assert hashlib.file_digest(f, "md5").hexdigest() == md5, f"{n}: wrong checksum"
    if not all((WORK / "unpacked" / n[:-4]).exists() for n in FILES):
        (WORK / "unpacked").mkdir(exist_ok=True)
        subprocess.run([sys.executable, str(HERE / "code/unpack.py"), "--extract"], check=True, stdout=subprocess.DEVNULL)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--maps", default="X0"); p.add_argument("--download", action="store_true"); q = p.parse_args(); maps = q.maps.split(",")
    assert set(maps) <= set(DEV) or set(maps) <= set(FINAL), f"choose from {DEV} or from {FINAL}"
    prepare(q.download); sys.path.insert(0, str(HERE / "code")); import elib
    for m in dict.fromkeys(DEV + maps):                      # the learned version also uses the other development maps
        if not (elib.CACHE / f"{m}.npz").exists(): print("reading map", m, flush=True); elib.build(m)
    subprocess.run([sys.executable, str(HERE / "code/run_ctrl.py"), ",".join(maps)], check=True, stdout=subprocess.DEVNULL)
    C = pickle.load(open(WORK / f"out/ctrl_{'final' if maps[0] in FINAL else 'dev'}.pkl", "rb"))
    saved = json.loads((HERE.parent / "results/second_dataset.json").read_text())["maps"]
    names = (("straight lines", "linear", "linear"), ("learned, 50 full curves", "mix", "learned_50"), ("ours, same 50 curves", "A1", "a1_50"))
    print("\nMedian error over pixels in contact, 50 full curves taken from the same map, never scored")
    for mp in maps:
        for m in (13, 26, 64):
            for label, method, key in names:
                if method == "A1" and m == 64: continue
                v = [sum(x[k] for x in C if x["map"] == mp and x["m"] == m and x["n"] == 50 and x["method"] == method) / sum(x["map"] == mp and x["m"] == m and x["n"] == 50 and x["method"] == method for x in C) for k in ("rmse", "peak", "adhesion")]
                s = saved[f"{mp}|{m}"][key]; print(f"  {mp:4s}{m:3d} of 255 points  {label:26s} curve {v[0]:6.3f}  peak {v[1]:6.3f}  adhesion {v[2]:6.3f} nN   saved: {s['rmse']:.3f} {s['peak']:.3f} {s['adhesion']:.3f}")


if __name__ == "__main__":
    main()
