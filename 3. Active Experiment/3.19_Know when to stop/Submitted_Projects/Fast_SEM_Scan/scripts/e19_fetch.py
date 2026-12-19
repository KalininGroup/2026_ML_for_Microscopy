"""E19: fetch the eight new test images from Zenodo, one zip member at a time, by HTTP range.

Rule (logs/e19_choices_before_run.md, fixed before any chosen image was opened): one image per
condition, the highest-numbered high-resolution BSE image of the condition that is not excluded.
The rule is applied here to the file names in each zip's central directory alone; no image is
opened before its member name is fixed. "High resolution" = a full-size member directly inside
the condition folder (uncompressed size >= 40 MB, i.e. the 4096 x 3775 RGB TIFF), not the small
2.9 MB ETD/Led views and not the files in the "Image Analysis" sub-folders (published masks).

Two ties the choices file does not settle (16 % Cr only), broken from the names alone:
  row 6 "980 C, longest hold": 90 min exists twice, "HCCI_980C_10_90min" (10 C/min, WC) and
  "HCCI_980C_15_90min" (files named 1Q9890A..., i.e. the 1 C/min series of the ETD zip).
  row 7 "980 C, 0 min": "HCCI_980C_10_0h" (10 C/min, WC) and "HCCI_980C_15_0min" (1Q9800A...).
  Both take the 10 C/min water-quenched folder: same heating rate and quench as row 8 and as the
  26 % Cr rows, and the "15" folders mix two series (1Q98.. names and 15 C/min AC names).

Downloads: single members only, never a whole zip; range reads of at most CHUNK bytes, one
request at a time, retries with growing pauses (Zenodo gave 500/504 on 16 Dec 2026). Each member
is checked against the zip's CRC-32 and size, then stored with its original compressed bytes as a
one-member zip in data/e19/raw/ (so the exact Zenodo bytes are kept and any unzip tool opens it).
Only metadata (FEI tag 34682) is read from the TIFF here, for the manifest; no pixels are used.

Usage:  python scripts/e19_fetch.py [--list-only]
Writes: data/e19/raw/*.zip, data/e19/raw/zenodo_<record>.json,
        results/e19_new_metal/manifest.csv
"""
import argparse
import csv
import hashlib
import io
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "e19" / "raw"
MANIFEST = ROOT / "results" / "e19_new_metal" / "manifest.csv"
UA = {"User-Agent": "range-reader/1.0"}
CHUNK = 2 << 20  # 2 MiB per range request
MIN_FULL_SIZE = 40_000_000
MAX_TOTAL_MB = 300

R26, R16 = 17952701, 17722651
ZIP26_10, ZIP26_1 = "Image Analysis HR_10.zip", "Image Analysis HR_1.zip"
ZIP16 = "HCCI_15Cr -  Image Analysis.zip"

# Excluded because a research agent opened them during the search (choices file).
EXCLUDED = {
    (R26, "980_10_6h"): {1, 2, 5},
    (R26, "980_10_0h"): {1},
    (R26, "900_10_6h"): {1},
    (R26, "980_1_6h"): {1},
    (R26, "800_1_0h"): {2},
    (R16, "980_10_0h"): {1},
    (R16, "980_15_30min"): {2},
}

# row, alloy, condition, record, zip, folder, exclusion key, expected member (from the saved
# listing; the script re-applies the rule to the live central directory and stops on mismatch)
ROWS = [
    (1, "26 % Cr", "980 C, 10 C/min, 6 h, water-quenched", R26, ZIP26_10,
     "Image Analysis HR_10/980_10_6h_WC_Murakami HR/", (R26, "980_10_6h"),
     "Image Analysis HR_10/980_10_6h_WC_Murakami HR/26Cr_980_6h_WC_007.tif"),
    (2, "26 % Cr", "980 C, 1 C/min, 6 h, water-quenched", R26, ZIP26_1,
     "Image Analysis HR_1/980_1_6h_WC_Murakami HR/", (R26, "980_1_6h"),
     "Image Analysis HR_1/980_1_6h_WC_Murakami HR/20230707_26Cr_980_1_6h_WC_Murakami HR_007.tif"),
    (3, "26 % Cr", "980 C, 10 C/min, 0 h, furnace-cooled", R26, ZIP26_10,
     "Image Analysis HR_10/980_10_0_FC_High resolution Murakami/", None,
     "Image Analysis HR_10/980_10_0_FC_High resolution Murakami/"
     "20230217_26Cr_980_10_0_FC_High resolution Murakami_vcd_008.tif"),
    (4, "26 % Cr", "900 C, 10 C/min, 6 h, water-quenched", R26, ZIP26_10,
     "Image Analysis HR_10/900_10_6h_WC_Murakami high resolution/", (R26, "900_10_6h"),
     "Image Analysis HR_10/900_10_6h_WC_Murakami high resolution/20230202_26Cr_900_10_6h_WC_006.tif"),
    (5, "26 % Cr", "800 C, 10 C/min, 0 h, water-quenched", R26, ZIP26_10,
     "Image Analysis HR_10/800_10_0h_WC_murakami_high-resolution/", None,
     "Image Analysis HR_10/800_10_0h_WC_murakami_high-resolution/"
     "20220506_800_10_0h_WC_murakami_high-resolution_vCD_007.tif"),
    (6, "16 % Cr", "980 C, 10 C/min, 90 min, water-quenched", R16, ZIP16,
     "HCCI_15Cr -  Image Analysis/HCCI_980C_10_90min/", None,
     "HCCI_15Cr -  Image Analysis/HCCI_980C_10_90min/20240319_16Cr_Q90_10C-min_WC_006.tif"),
    (7, "16 % Cr", "980 C, 10 C/min, 0 h, water-quenched", R16, ZIP16,
     "HCCI_15Cr -  Image Analysis/HCCI_980C_10_0h/", (R16, "980_10_0h"),
     "HCCI_15Cr -  Image Analysis/HCCI_980C_10_0h/980_10_0h_WC_Murakami_Vcd_007.tif"),
    (8, "16 % Cr", "800 C, 10 C/min, 0 h, water-quenched", R16, ZIP16,
     "HCCI_15Cr -  Image Analysis/HCCI_800C_10_0h/", None,
     "HCCI_15Cr -  Image Analysis/HCCI_800C_10_0h/800_10_0h_WC_Murakami_Vcd_004.tif"),
]

RULE_NOTES = {
    1: "highest number of 001,002,003,005,006,007 after excluding 001,002,005",
    2: "highest number of 001,002,003,004,006,007 after excluding 001",
    3: "furnace-cooled folder exists, so no water-quenched fallback; highest of vcd_002..008",
    4: "highest number of 001..006 after excluding 001",
    5: "highest number of vCD_001,003..007; the excluded 800_1_0h 002 is another heating rate",
    6: ("tie: 90 min is the longest hold in two folders; took HCCI_980C_10_90min (10 C/min, WC) "
        "over HCCI_980C_15_90min (1Q9890A.., 1 C/min series) to match the heating rate and quench "
        "of rows 7 and 8; highest of 001,003..006"),
    7: ("tie: 0 min at 980 C in two folders; took HCCI_980C_10_0h (10 C/min, WC) over "
        "HCCI_980C_15_0min (1Q9800A..); highest of 001,002,004,005,007 after excluding 001"),
    8: "only 800 C folder; highest of 001..004",
}
CONDITION_KEYS = {1: "980_10_6h_WC", 2: "980_1_6h_WC", 3: "980_10_0h_FC", 4: "900_10_6h_WC",
                  5: "800_10_0h_WC", 6: "980_10_90min_WC", 7: "980_10_0h_WC", 8: "800_10_0h_WC"}


def log(*a):
    print(*a, flush=True)


def fetch(url, headers=None, timeout=180, tries=9):
    """GET with retries and growing pauses (15 s, 30 s, 60 s, ... capped at 300 s)."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read(), dict(r.headers)
        except Exception as e:  # noqa: BLE001 - network errors of every kind are retried
            wait = min(300, 15 * 2 ** k)
            if isinstance(e, urllib.error.HTTPError):
                if e.code in (403, 404, 416):
                    raise
                ra = e.headers.get("Retry-After") if e.headers else None
                if ra and ra.isdigit():
                    wait = max(wait, int(ra))
            if k == tries - 1:
                raise
            log(f"    retry {k + 1}/{tries - 1} in {wait} s after {type(e).__name__}: {e}")
            time.sleep(wait)


def fetch_range(url, start, end):
    """Bytes start..end inclusive; insists on a 206 answer of the right length."""
    for k in range(4):
        status, data, _ = fetch(url, {"Range": f"bytes={start}-{end}"})
        if status == 206 and len(data) == end - start + 1:
            return data
        log(f"    bad range answer (status {status}, {len(data)} bytes), again")
        time.sleep(15 * 2 ** k)
    raise OSError(f"range {start}-{end} failed")


def record(rec):
    path = RAW / f"zenodo_{rec}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    _, data, _ = fetch(f"https://zenodo.org/api/records/{rec}")
    path.write_bytes(data)
    return json.loads(data)


def central_directory(url, size):
    tail_len = min(size, 65557)
    tail = fetch_range(url, size - tail_len, size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise OSError("no end-of-central-directory record")
    (_, _, _, _, n_entries, cd_size, cd_off, _) = struct.unpack("<IHHHHIIH", tail[i:i + 22])
    if cd_off == 0xFFFFFFFF or n_entries == 0xFFFF or cd_size == 0xFFFFFFFF:
        j = tail.rfind(b"PK\x06\x07", 0, i)
        z64_off = struct.unpack("<Q", tail[j + 8:j + 16])[0]
        z64 = fetch_range(url, z64_off, z64_off + 55)
        n_entries, cd_size, cd_off = struct.unpack("<QQQ", z64[32:56])
    cd = b"".join(fetch_range(url, s, min(s + CHUNK, cd_off + cd_size) - 1)
                  for s in range(cd_off, cd_off + cd_size, CHUNK))
    out, p = {}, 0
    for _ in range(n_entries):
        if cd[p:p + 4] != b"PK\x01\x02":
            raise OSError("bad central directory entry")
        (flag, method, mtime, mdate, crc, csize, usize, nlen, xlen, clen) = struct.unpack(
            "<HHHHIIIHHH", cd[p + 8:p + 34])
        off = struct.unpack("<I", cd[p + 42:p + 46])[0]
        raw_name = cd[p + 46:p + 46 + nlen]
        name = raw_name.decode("utf-8" if flag & 0x800 else "cp437")
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        if 0xFFFFFFFF in (csize, usize, off):
            q = 0
            while q < len(extra):
                hid, hlen = struct.unpack("<HH", extra[q:q + 4])
                if hid == 1:
                    vals = list(struct.unpack(f"<{hlen // 8}Q", extra[q + 4:q + 4 + hlen // 8 * 8]))
                    if usize == 0xFFFFFFFF:
                        usize = vals.pop(0)
                    if csize == 0xFFFFFFFF:
                        csize = vals.pop(0)
                    if off == 0xFFFFFFFF:
                        off = vals.pop(0)
                q += 4 + hlen
        out[name] = dict(name=name, raw_name=raw_name, flag=flag, method=method, mtime=mtime,
                         mdate=mdate, crc=crc, csize=csize, usize=usize, offset=off)
        p += 46 + nlen + xlen + clen
    return out


def number_of(name):
    m = re.search(r"(\d+)\.tif$", name, re.I)
    return int(m.group(1)) if m else None


def apply_rule(cd, folder, excl_key):
    """Members directly in `folder`, full size, numbered, not excluded; return the highest."""
    excluded = EXCLUDED.get(excl_key, set()) if excl_key else set()
    cands = []
    for name, e in cd.items():
        if not name.startswith(folder) or "/" in name[len(folder):]:
            continue
        if not name.lower().endswith((".tif", ".tiff")) or e["usize"] < MIN_FULL_SIZE:
            continue
        n = number_of(name)
        if n is None or n in excluded:
            continue
        cands.append((n, name))
    if not cands:
        raise SystemExit(f"no candidate in {folder}")
    return max(cands)[1], sorted(n for n, _ in cands)


def download_member(url, e, part):
    head = fetch_range(url, e["offset"], e["offset"] + 30 + 2048 - 1)
    if head[:4] != b"PK\x03\x04":
        raise OSError("bad local header")
    nlen, xlen = struct.unpack("<HH", head[26:30])
    start = e["offset"] + 30 + nlen + xlen
    end = start + e["csize"]
    have = part.stat().st_size if part.exists() else 0
    with open(part, "ab") as f:
        pos = start + have
        while pos < end:
            stop = min(pos + CHUNK, end)
            f.write(fetch_range(url, pos, stop - 1))
            f.flush()
            pos = stop
            log(f"    {100 * (pos - start) / e['csize']:5.1f} %  ({(pos - start) / 1e6:.1f} MB)")
            time.sleep(0.5)
    return part.read_bytes()


def inflate_check(e, comp):
    if e["method"] == 8:
        data = zlib.decompressobj(-15).decompress(comp)
    elif e["method"] == 0:
        data = comp
    else:
        raise OSError(f"unsupported compression method {e['method']}")
    if len(data) != e["usize"] or (zlib.crc32(data) & 0xFFFFFFFF) != e["crc"]:
        raise OSError("size or CRC-32 mismatch")
    return data


def write_one_member_zip(path, e, comp):
    """A valid zip holding the member's original compressed bytes, CRC and sizes."""
    name = Path(e["name"]).name.encode("utf-8")
    flag = 0x800 if any(b > 127 for b in name) else 0
    lh = struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, flag, e["method"], e["mtime"], e["mdate"],
                     e["crc"], e["csize"], e["usize"], len(name), 0) + name
    ch = struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, flag, e["method"], e["mtime"],
                     e["mdate"], e["crc"], e["csize"], e["usize"], len(name), 0, 0, 0, 0, 0, 0) + name
    eocd = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, 1, 1, len(ch), len(lh) + len(comp), 0)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(lh)
        f.write(comp)
        f.write(ch)
        f.write(eocd)
    tmp.replace(path)


def fei_metadata(tif_bytes):
    import tifffile

    with tifffile.TiffFile(io.BytesIO(tif_bytes)) as t:
        pg = t.pages[0]
        md = t.fei_metadata or {}
        return pg.shape, str(pg.dtype), md


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list-only", action="store_true", help="apply the rule and stop")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    recs = {rec: record(rec) for rec in (R26, R16)}
    files = {(rec, f["key"]): f for rec, j in recs.items() for f in j["files"]}
    cds = {}
    chosen = []
    for row, alloy, cond, rec, zkey, folder, excl, expected in ROWS:
        f = files[(rec, zkey)]
        if (rec, zkey) not in cds:
            log(f"reading central directory of {rec} / {zkey} ({f['size'] / 1e6:.0f} MB zip)")
            cds[(rec, zkey)] = central_directory(f["links"]["self"], f["size"])
        name, numbers = apply_rule(cds[(rec, zkey)], folder, excl)
        log(f"row {row}: candidates {numbers} -> {name}")
        if name != expected:
            raise SystemExit(f"row {row}: rule gives {name!r}, expected {expected!r}; stopping")
        chosen.append((row, alloy, cond, rec, zkey, f, cds[(rec, zkey)][name]))
    total = sum(c[6]["csize"] for c in chosen)
    log(f"8 members, {total / 1e6:.1f} MB compressed")
    if total / 1e6 > MAX_TOTAL_MB:
        raise SystemExit("over the size limit")
    if args.list_only:
        return

    rows = []
    for row, alloy, cond, rec, zkey, f, e in chosen:
        base = re.sub(r"\s+", "_", Path(e["name"]).name)
        out = RAW / f"e19_r{row}_{rec}__{Path(base).stem}.zip"
        if out.exists():
            import zipfile

            with zipfile.ZipFile(out) as z:
                info = z.infolist()[0]
                if info.CRC != e["crc"] or info.file_size != e["usize"]:
                    raise SystemExit(f"{out.name} exists but does not match the zip entry")
                data = z.read(info)
            log(f"row {row}: already have {out.name}")
        else:
            log(f"row {row}: fetching {e['name']} ({e['csize'] / 1e6:.1f} MB compressed)")
            part = RAW / (out.name + ".part")
            comp = download_member(f["links"]["self"], e, part)
            if len(comp) != e["csize"]:
                part.unlink()
                raise SystemExit("compressed size mismatch; partial file removed, run again")
            try:
                data = inflate_check(e, comp)
            except OSError:
                part.unlink()
                raise
            write_one_member_zip(out, e, comp)
            part.unlink()
            del comp
        sha = hashlib.sha256(data).hexdigest()
        shape, dtype, md = fei_metadata(data)
        del data
        scan, ebeam, img = md.get("Scan", {}), md.get("EBeam", {}), md.get("Image", {})
        det, beam = md.get("Detectors", {}), md.get("Beam", {})
        px = scan.get("PixelWidth")
        resx, resy = img.get("ResolutionX"), img.get("ResolutionY")
        hfw = ebeam.get("HFW")
        check = (f"HFW/ResolutionX = {hfw / resx * 1e9:.3f} nm" if hfw and resx else "no HFW")
        rows.append({
            "row": row, "condition_key": CONDITION_KEYS[row], "alloy": alloy, "condition": cond,
            "record": rec, "zenodo_doi": f"10.5281/zenodo.{rec}", "licence": recs[rec]["metadata"]["license"]["id"],
            "zip": zkey, "zip_size": f["size"], "zip_checksum": f["checksum"], "member": e["name"],
            "member_size": e["usize"], "member_compressed_size": e["csize"],
            "member_crc32": f"{e['crc']:08x}", "member_sha256": sha,
            "raw_file": out.relative_to(ROOT).as_posix(), "raw_file_size": out.stat().st_size,
            "tiff_shape": "x".join(map(str, shape)), "tiff_dtype": dtype,
            "pixel_size_nm": round(px * 1e9, 4) if px else "",
            "pixel_size_source": f"FEI tag 34682 [Scan] PixelWidth; check {check}",
            "pixel_height_nm": round(scan.get("PixelHeight", 0) * 1e9, 4),
            "image_rows_metadata": resy, "databar_height": md.get("PrivateFei", {}).get("DatabarHeight", ""),
            "dwell_us": round(scan.get("Dwelltime", 0) * 1e6, 3), "hv_kv": (beam.get("HV") or ebeam.get("HV", 0)) / 1000,
            "detector": det.get("Name", ""), "detector_mode": det.get("Mode", ""),
            "hfw_um": round(hfw * 1e6, 3) if hfw else "", "acquired": md.get("User", {}).get("Date", ""),
            "rule_notes": RULE_NOTES[row], "substitution": "none",
        })
        log(f"    sha256 {sha[:16]}..  px {px}  dwell {scan.get('Dwelltime')}  det {det.get('Name')}")
    with open(MANIFEST, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    total_disk = sum(p.stat().st_size for p in RAW.iterdir() if p.is_file())
    log(f"wrote {MANIFEST} ; data/e19/raw holds {total_disk / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
