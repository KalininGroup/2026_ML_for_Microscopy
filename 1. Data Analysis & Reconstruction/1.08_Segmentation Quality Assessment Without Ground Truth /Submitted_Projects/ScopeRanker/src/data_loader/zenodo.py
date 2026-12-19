"""Download the challenge datasets from Zenodo (public records). Uses only the standard library."""
from __future__ import annotations
import hashlib, http.client, json, tarfile, time, urllib.request, zipfile
from pathlib import Path
from urllib.parse import quote

API = "https://zenodo.org/api/records/{}"
DATASETS = {"cryoet": "24830753", "placenta": "24831145", "fibsem": "24786597"}
UA = {"User-Agent": "MicroScanAI/1.0"}


def _get_json(url, timeout=60, retries=8, wait=5.0):
    """Zenodo occasionally answers 500 or times out; retry a few times before giving up."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except (OSError, http.client.HTTPException):
            if attempt == retries - 1:
                raise
            time.sleep(wait)


def parse_files(rec: dict, record_id) -> list:
    """Handles both the legacy list format and the newer {'entries': ...} format."""
    files = rec.get("files", [])
    if isinstance(files, dict):
        files = files.get("entries", [])
        files = list(files.values()) if isinstance(files, dict) else files
    out = []
    for f in files:
        key = f.get("key") or f.get("filename")
        if not key:
            continue
        links = f.get("links", {})
        url = links.get("content") or links.get("self") or \
            f"https://zenodo.org/api/records/{record_id}/files/{quote(key)}/content"
        out.append({"key": key, "size": int(f.get("size", 0) or 0), "checksum": f.get("checksum"), "url": url})
    return out


def list_files(record_id):
    rec = _get_json(API.format(record_id))
    return parse_files(rec, record_id), rec.get("metadata", {}).get("title", "")


def _safe_target(dest: Path, key: str) -> Path:
    p = (dest / key).resolve()
    if dest.resolve() not in p.parents and p != dest.resolve():
        raise ValueError(f"Unsafe file name from server: {key}")
    return p


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def download_file(item: dict, dest, progress=None, max_retries=50, wait=5.0) -> Path:
    """Resumable download with MD5 verification when Zenodo provides a checksum.
    A dropped connection keeps the partial file and resumes with an HTTP Range request; the
    checksum is only checked once the expected number of bytes has arrived."""
    dest = Path(dest)
    target = _safe_target(dest, item["key"])
    target.parent.mkdir(parents=True, exist_ok=True)
    size = item["size"]
    if target.exists() and (not size or target.stat().st_size == size):
        return target
    part = target.with_name(target.name + ".part")
    failures = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if size and have > size:
            part.unlink()
            have = 0
        if size and have == size:
            break
        headers = dict(UA)
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(item["url"], headers=headers), timeout=60) as r:
                resumed = have and getattr(r, "status", 200) == 206
                done = have if resumed else 0
                with open(part, "ab" if resumed else "wb") as fh:
                    while chunk := r.read(1 << 20):
                        fh.write(chunk)
                        done += len(chunk)
                        failures = 0
                        if progress:
                            progress(item["key"], done, size)
            if not size:
                break
            if done <= have:      # stream ended without new data
                raise OSError("empty response")
        except (OSError, http.client.HTTPException) as e:
            failures += 1
            if failures > max_retries:
                raise IOError(f"Download of {item['key']} kept failing ({e}); partial file kept, run again to resume")
            time.sleep(wait)
    cs = item.get("checksum") or ""
    if cs.startswith("md5:") and _md5(part) != cs[4:]:
        part.unlink()
        raise IOError(f"Checksum mismatch for {item['key']}; partial file removed, please retry")
    part.replace(target)
    return target


def extract_archives(dest):
    dest = Path(dest)
    done = []
    for f in sorted(dest.rglob("*")):
        out = f.with_name(f.name.split(".")[0])
        if f.suffix.lower() == ".zip" and not out.exists():
            with zipfile.ZipFile(f) as z:
                z.extractall(out)
            done.append(str(out))
        elif f.name.lower().endswith((".tar", ".tar.gz", ".tgz")) and not out.exists():
            with tarfile.open(f) as t:
                try:
                    t.extractall(out, filter="data")
                except TypeError:
                    t.extractall(out)
            done.append(str(out))
    return done


def download_record(record_id, dest, include=None, extract=True, progress=None):
    items, title = list_files(record_id)
    if include:
        items = [i for i in items if any(s.lower() in i["key"].lower() for s in include)]
    paths = [download_file(i, dest, progress) for i in items]
    return {"title": title, "files": [str(p) for p in paths], "extracted": extract_archives(dest) if extract else []}
