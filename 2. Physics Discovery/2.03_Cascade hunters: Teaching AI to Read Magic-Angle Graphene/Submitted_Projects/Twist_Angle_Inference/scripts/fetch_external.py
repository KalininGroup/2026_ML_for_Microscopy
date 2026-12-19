"""Fetch every external file module A's real-data analysis uses, with checksums. See docs/REPRODUCE_A.md.

    python scripts/fetch_external.py                 # download what is missing into ~/ch-data-scout, verify all
    python scripts/fetch_external.py --check         # verify existing files only, no network
    python scripts/fetch_external.py --dest DIR      # another location (then pass DIR to the scripts' options)

All sources are CC BY 4.0 Zenodo records released with the papers; cite the paper and the record when
using them. Files go outside the repository and are never committed (data/ and *.npz are git-ignored,
and the scripts read them by path). The organisers' own converted panels come from the Hugging Face
dataset via `cascade_hunters` and are not fetched here.
"""
import argparse, hashlib, sys, time, urllib.request, zipfile
from pathlib import Path

ZEN = "https://zenodo.org/records/{rec}/files/{name}?download=1"
SOURCES = [  # (path under dest, record, file name, md5, used by)
    *[(f"wong2020/ext_fig_{p}_{k}", 3653524, f"ext_fig_{p}_{k}", m, "real_twist_scaling, a_sample_table, a_figures")
      for (p, k), m in {("4a", "bias"): "64ab6b327d7835c7ad2cd6d2fcc31afd", ("4a", "didv"): "1be16ea84a5090e050b8e4fea6bc9b30",
                        ("4a", "gate"): "bba26fa1725e078a4a27e8ec5d6c96d6", ("4b", "bias"): "f1c92ccab881036cbe31cc096203736f",
                        ("4b", "didv"): "4884285d6cc0b3680f7d64958f5204be", ("4b", "gate"): "11a1fc645dcb786fa64bcb351af6565f"}.items()],
    ("oh2021_zenodo/fig1f", 5722484, "fig1f", "8c3ea5b80f0904d5290dfdad37fe1a39", "real_oh_device_b, a_sample_table"),
    ("choi2021/data.zip", 5173159, "data.zip", "c218a01a2dda111eefca3947bbaa5b9e",
     "real_choi_twist, real_choi_temperature, a_sample_table, a_figures"),
]
CHOI_FOLDERS = ("Fig1/Fig1c", "Fig2/Fig2f", "Fig2/Fig2g", "Fig2/Fig2h",
                "Fig4/Fig4a", "Fig4/Fig4f", "Fig4/Fig4g", "Fig4/Fig4h", "Fig4/Fig4i")
UA = {"User-Agent": "cascade-hunters-reproduce/1.0"}


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, path, tries=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(path); return
        except Exception as e:                                       # Zenodo rate-limits bursts (HTTP 403/429)
            print(f"   {path.name}: attempt {i + 1} failed ({e}); waiting {30 * (i + 1)} s")
            time.sleep(30 * (i + 1))
    raise SystemExit(f"could not download {url}")


def extract_choi(zpath, work):
    with zipfile.ZipFile(zpath) as zf:
        want = [n for n in zf.namelist() if n.endswith(".dat") and any(n.startswith(f + "/") for f in CHOI_FOLDERS)]
        assert want and all(not n.startswith("/") and ".." not in Path(n).parts for n in want), "unexpected zip members"
        zf.extractall(work, members=want)
    return len(want)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=Path.home() / "ch-data-scout")
    ap.add_argument("--check", action="store_true", help="verify existing files only; no network")
    a = ap.parse_args()
    dest, bad = a.dest.expanduser(), 0
    for rel, rec, name, want, used in SOURCES:
        p = dest / rel
        if not p.exists() and not a.check:
            print(f"downloading {rel} (Zenodo {rec})"); download(ZEN.format(rec=rec, name=name), p)
        got = md5(p) if p.exists() else "missing"
        ok = got == want; bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {rel:<28} {got}  (Zenodo {rec}; used by {used})")
    z = dest / "choi2021" / "data.zip"
    if z.exists() and md5(z) == SOURCES[-1][3]:
        work = dest / "choi2021" / "extracted"
        if a.check:
            n = sum(len(list((work / f).glob("*.dat"))) for f in CHOI_FOLDERS)
            print(f"{'ok ' if n else 'BAD'} choi2021/extracted: {n} .dat files in {len(CHOI_FOLDERS)} folders"); bad += not n
        else:
            print(f"ok  choi2021/extracted: {extract_choi(z, work)} .dat files in {len(CHOI_FOLDERS)} folders")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
