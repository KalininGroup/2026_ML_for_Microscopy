"""Download the challenge dataset from NOMAD into data/raw/.

Usage: python3 scripts/download_data.py
Standard library only. Safe to re-run: files with the right size are skipped.
"""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

UPLOAD_ID = "NE1mfyAZTMGXYMzBg_bhCQ"
API = f"https://nomad.physik.hu-berlin.de/backend/api/v1/uploads/{UPLOAD_ID}"
DEST = (Path(__file__).resolve().parent.parent / "data" / "raw").resolve()
SKIP_DIRS = {".ipynb_checkpoints"}


def list_files(directory=""):
    """Yield (path, size) for every file below directory."""
    page = 1
    while True:
        url = f"{API}/rawdir/{quote(directory)}?page_size=100&page={page}"
        with urlopen(url, timeout=60) as response:
            listing = json.load(response)
        for item in listing["directory_metadata"]["content"]:
            path = f"{directory}/{item['name']}".lstrip("/")
            if item["is_file"]:
                yield path, item["size"]
            elif item["name"] not in SKIP_DIRS:
                yield from list_files(path)
        if page * 100 >= listing["pagination"]["total"]:
            return
        page += 1


def download(file):
    path, size = file
    target = (DEST / path).resolve()
    if not target.is_relative_to(DEST):
        raise ValueError(f"Unsafe path from server: {path}")
    if target.exists() and target.stat().st_size == size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with urlopen(f"{API}/raw/{quote(path)}", timeout=120) as response:
        with partial.open("wb") as out:
            shutil.copyfileobj(response, out)
    if partial.stat().st_size != size:
        raise OSError(f"{path}: got {partial.stat().st_size} bytes, expected {size}")
    partial.replace(target)
    print(f"{size / 1e6:8.1f} MB  {path}", flush=True)


def main():
    files = list(list_files())
    total = sum(size for _, size in files)
    print(f"{len(files)} files, {total / 1e6:.0f} MB -> {DEST}", flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, files))
    print("Done, all file sizes verified.")


if __name__ == "__main__":
    main()
