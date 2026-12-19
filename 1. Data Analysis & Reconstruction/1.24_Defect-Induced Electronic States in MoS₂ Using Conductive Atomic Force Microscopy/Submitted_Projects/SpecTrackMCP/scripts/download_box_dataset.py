"""Download Challenge 1.24 public Box shared folder (Datasets 1–4 .ibw files + sample reference PNGs)."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import httpx


SHARED_NAME = "spb7ag52o64ahdscqbahuyvs6evp7nsm"
BASE_URL = "https://ucmerced.app.box.com"
ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "data" / "raw"


def fetch_folder_items(client: httpx.Client, folder_id: int | None = None) -> List[Dict]:
    """Fetch all paginated items inside a public Box shared folder."""
    all_items: List[Dict] = []
    page = 1
    while True:
        if folder_id is None:
            url = f"{BASE_URL}/s/{SHARED_NAME}?page={page}"
        else:
            url = f"{BASE_URL}/s/{SHARED_NAME}/folder/{folder_id}?page={page}"
        resp = client.get(url, follow_redirects=True, timeout=30.0)
        resp.raise_for_status()
        m = re.search(r"Box\.postStreamData\s*=\s*(\{.*?\});", resp.text)
        if not m:
            break
        data = json.loads(m.group(1))
        sf = data.get("/app-api/enduserapp/shared-folder", {})
        items = sf.get("items", [])
        if not items:
            break
        all_items.extend(items)
        page_count = int(sf.get("pageCount", 1))
        if page >= page_count:
            break
        page += 1
    return all_items


def collect_download_plan(client: httpx.Client, include_all_pngs: bool = False) -> List[Tuple[str, Path, int]]:
    """Walk Dataset 1..4 folders and collect (typedID, local_path, expected_size) tuples."""
    plan: List[Tuple[str, Path, int]] = []
    top_items = fetch_folder_items(client, None)
    ds_folders = sorted([it for it in top_items if it.get("type") == "folder"], key=lambda x: x["name"])

    for ds in ds_folders:
        ds_name = ds["name"]
        sub_items = fetch_folder_items(client, int(ds["id"]))
        for sub in sub_items:
            if sub.get("type") == "folder":
                sub_name = sub["name"]
                files = fetch_folder_items(client, int(sub["id"]))
                if sub_name.lower() == "ibw":
                    for f in files:
                        if f.get("type") == "file" and f["name"].lower().endswith(".ibw"):
                            plan.append((f["typedID"], OUT_ROOT / ds_name / "IBW" / f["name"], int(f.get("itemSize", 0))))
                elif sub_name.lower() == "images":
                    pngs = sorted([f for f in files if f.get("type") == "file" and f["name"].lower().endswith(".png")], key=lambda x: x["name"])
                    chosen = pngs if include_all_pngs else pngs[:3]
                    for f in chosen:
                        plan.append((f["typedID"], OUT_ROOT / ds_name / "Images" / f["name"], int(f.get("itemSize", 0))))
            elif sub.get("type") == "file" and sub["name"].lower().endswith(".ibw"):
                plan.append((sub["typedID"], OUT_ROOT / ds_name / "IBW" / sub["name"], int(sub.get("itemSize", 0))))

    return plan


async def download_one(
    sem: asyncio.Semaphore,
    client: httpx.AsyncClient,
    typed_id: str,
    dest: Path,
    expected_size: int,
    stats: Dict[str, int],
) -> None:
    if dest.exists() and (expected_size == 0 or dest.stat().st_size == expected_size):
        stats["skipped"] += 1
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/index.php?rm=box_download_shared_file&shared_name={SHARED_NAME}&file_id={typed_id}"
    async with sem:
        for attempt in range(3):
            try:
                async with client.stream("GET", url, follow_redirects=True, timeout=60.0) as r:
                    r.raise_for_status()
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    with open(tmp, "wb") as fh:
                        async for chunk in r.aiter_bytes(chunk_size=131072):
                            fh.write(chunk)
                    tmp.replace(dest)
                stats["downloaded"] += 1
                total_done = stats["downloaded"] + stats["skipped"]
                if total_done % 25 == 0 or total_done == stats["total"]:
                    print(f"[BoxDownloader] Progress: {total_done}/{stats['total']} (new={stats['downloaded']}, skipped={stats['skipped']}, failed={stats['failed']})", flush=True)
                return
            except Exception as exc:
                if attempt == 2:
                    stats["failed"] += 1
                    print(f"[BoxDownloader] FAILED {dest.name}: {exc}", flush=True)
                else:
                    await asyncio.sleep(1.5 * (attempt + 1))


async def run_downloads(plan: List[Tuple[str, Path, int]], concurrency: int = 8) -> Dict[str, int]:
    sem = asyncio.Semaphore(concurrency)
    stats = {"total": len(plan), "downloaded": 0, "skipped": 0, "failed": 0}
    async with httpx.AsyncClient(headers={"User-Agent": "SpectroTrack-MCP/1.0"}) as client:
        tasks = [download_one(sem, client, tid, path, sz, stats) for tid, path, sz in plan]
        await asyncio.gather(*tasks)
    return stats


def main():
    with httpx.Client(headers={"User-Agent": "SpectroTrack-MCP/1.0"}) as client:
        print("[BoxDownloader] Discovering Dataset 1..4 files from Box public shared folder...", flush=True)
        plan = collect_download_plan(client, include_all_pngs=False)

    total_mb = sum(sz for _, _, sz in plan) / (1024 * 1024)
    print(f"[BoxDownloader] Found {len(plan)} files ({total_mb:.1f} MB). Starting parallel download...", flush=True)
    stats = asyncio.run(run_downloads(plan, concurrency=8))
    print(f"[BoxDownloader] Finished: {stats}", flush=True)
    if stats["failed"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
