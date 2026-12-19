"""P2 step 1: fetch the 12 regions' images and masks from the three OTHER microscopes.

    python -I scripts/other_sem_fetch.py              # list, estimate, fetch within budget
    python -I scripts/other_sem_fetch.py --list-only  # central directory sizes only

Selection (metadata only, data/raw/Metadata_All_Samples.xlsx): SEM in {Helios G4 PFIB CXe,
Zeiss Gemini, VEGA3 XMH} (never Helios NanoLab), Voltage 10000 V, Sample/Kind/Etching one of
the 12 regions in data/processed/index.json.
  tier 1: detectors BSE and SE      (fetched if the whole tier fits the budget)
  tier 2: detector InLens           (added only if the whole tier still fits)

Rules this script keeps:
- Individual members are read from the Zenodo ZIP (data/source.json) by HTTP Range,
  reusing reliable_sem.download.HTTPRangeReader with a 64 KiB read-ahead instead of 1 MiB;
  the 4.3 GB archive is never downloaded. ZIP CRC32 is checked by zipfile on every read.
- Download budget: 1.5e9 bytes received in total (central directory included); a tier
  is skipped if its estimate does not fit, and fetching stops if the count would pass it.
- Free space on the target drive is checked first and before every file: stop below 8 GB.
- Downloaded files are untrusted data: they go only to data/other_sem/raw/{Images,Masks}/
  under fixed names built from the integer file id (never from archive paths), and are
  only ever opened as images by scripts/other_sem_eval.py.
- Already present files with the right size and CRC32 are not fetched again.
Writes, before any member is fetched, results/other_sem/manifest.csv (file id, members,
region, SEM, detector, voltage, dwell, pixel size, planned resize) and manifest.meta.json
(timestamp, sha256); an existing manifest is never rewritten, the selection must match it.
Also writes results/other_sem/selection.csv (every selected image, present in the archive or
not), results/other_sem/downloads.csv (member, bytes, CRC32, SHA256) and fetch_log.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
import zipfile
import zlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reliable_sem.download import HTTPRangeReader  # noqa: E402

OTHER_SEMS = ("Helios G4 PFIB CXe", "Zeiss Gemini", "VEGA3 XMH")
TIERS = ((1, ("BSE", "SE")), (2, ("InLens",)))
GB = 1e9


class SmallChunkReader(HTTPRangeReader):
    """HTTPRangeReader with a smaller read-ahead, so a 100 KB mask does not cost 1 MiB."""

    min_chunk = 64 * 1024

    def read(self, size=-1):
        count = (
            self.size - self.pos
            if size is None or size < 0
            else min(size, self.size - self.pos)
        )
        if count <= 0:
            return b""
        parts = []
        while count:
            offset = self.pos - self._cache_start
            if not 0 <= offset < len(self._cache):
                self._cache_start = self.pos
                self._cache = self._fetch(
                    self.pos, min(self.size - 1, self.pos + max(count, self.min_chunk) - 1)
                )
                offset = 0
            part = self._cache[offset : offset + count]
            parts.append(part)
            self.pos += len(part)
            count -= len(part)
        return b"".join(parts)


def free_bytes(path: Path) -> int:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free


def nanolab_pixel_size(metadata: Path, index: Path) -> dict[str, float]:
    """Pixel size (m) of each region's Helios NanoLab bse_high acquisition (metadata only)."""
    df = pd.read_excel(metadata).set_index("File Name")
    out = {}
    for r in json.loads(index.read_text())["regions"]:
        row = df.loc[int(r["views"]["bse_high"]["file_id"])]
        if row["SEM"] != "Helios NanoLab":
            raise SystemExit(f"{r['roi']}: index.json bse_high is not a Helios NanoLab file")
        out[r["roi"]] = float(row["Pixel Size"])
    return out


def write_manifest(sel_df: pd.DataFrame, nl_px: dict, out: Path) -> None:
    """Fix the file list before any download or result: manifest.csv + manifest.meta.json.

    If a manifest already exists it is not rewritten; the current selection must match it.
    """
    m = pd.DataFrame({
        "file_id": sel_df.file_id,
        "image_member": [f"Images/{f}.png" for f in sel_df.file_id],
        "mask_member": [f"Masks/{f}_Mask.png" for f in sel_df.file_id],
        "roi": sel_df.roi, "specimen": sel_df.specimen, "kind": sel_df.kind,
        "etching": sel_df.etching, "sem": sel_df["sem"], "detector": sel_df.detector,
        "voltage": sel_df.voltage, "dwell_s": sel_df.dwell_s, "dwell_cat": sel_df.dwell_cat,
        "magnification": sel_df.magnification, "pixel_size_m": sel_df.pixel_size_m,
        "pixel_size_nanolab_m": [nl_px[r] for r in sel_df.roi],
        "tier": sel_df.tier, "in_archive": sel_df.in_archive,
    })
    m["native_scale_factor"] = (m.pixel_size_m / m.pixel_size_nanolab_m).round(6)
    # Plan: resize only if a file is in native pixels. The first fetched PFIB masks were
    # pixel-identical to the NanoLab mask of the region, in the same frame shape, so the
    # archive frames are registered to the NanoLab frame: planned resize "none". The eval
    # script re-checks this per image (own mask == NanoLab mask, same shape) and would use
    # native_scale_factor only for an image that fails the check (reported in mask_check.md).
    m["planned_resize"] = "none"
    path, meta_path = out / "manifest.csv", out / "manifest.meta.json"
    if path.exists():
        old = pd.read_csv(path)
        if sorted(old.file_id) != sorted(m.file_id):
            raise SystemExit(f"selection differs from the fixed {path}; refusing to continue")
        print(f"manifest fixed earlier ({path}); selection matches ({len(m)} images)")
        return
    m.to_csv(path, index=False)
    meta = {
        "created_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rows": len(m),
        "sha256_manifest_csv": hashlib.sha256(path.read_bytes()).hexdigest(),
        "selection": "SEM in " + ", ".join(OTHER_SEMS) + "; Voltage 10000 V; the 12 regions of "
                     "data/processed/index.json; tier 1 BSE+SE, tier 2 InLens (if budget remains)",
        "planned_resize": "none: archive frames are registered to the NanoLab frame (same shape, "
                          "mask identical to the region's NanoLab mask for the first fetched files); "
                          "re-checked per image before scoring, see mask_check.md",
        "note": "native_scale_factor = pixel_size_m / pixel_size_nanolab_m from the metadata; "
                "informational unless an image fails the registration check",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"manifest written: {path} ({len(m)} images)")


def select(metadata: Path, index: Path) -> pd.DataFrame:
    regions = {r["roi"]: r["specimen"] for r in json.loads(index.read_text())["regions"]}
    df = pd.read_excel(metadata)
    df["roi"] = df["Sample"].astype(str) + "_" + df["Kind"].astype(str) + "_" + df["Etching"].astype(str)
    sel = df[
        df["SEM"].isin(OTHER_SEMS)
        & (df["Voltage"].astype(float) == 10000)
        & df["roi"].isin(regions)
    ].copy()
    tier_of = {d: t for t, dets in TIERS for d in dets}
    sel = sel[sel["Detector"].isin(tier_of)]
    sel["tier"] = sel["Detector"].map(tier_of)
    sel["file_id"] = sel["File Name"].astype(int)
    return sel.sort_values(["tier", "SEM", "Detector", "roi", "Dwell Time cat"]).reset_index(drop=True)


def members_of(fid: int) -> list[tuple[str, str]]:
    return [("image", f"Images/{fid}.png"), ("mask", f"Masks/{fid}_Mask.png")]


def target_of(raw: Path, kind: str, fid: int) -> Path:
    # Fixed local names from the integer id only; archive paths are never used as paths.
    return raw / ("Images" if kind == "image" else "Masks") / (
        f"{fid}.png" if kind == "image" else f"{fid}_Mask.png"
    )


def crc_ok(path: Path, info: zipfile.ZipInfo) -> bool:
    if not path.exists() or path.stat().st_size != info.file_size:
        return False
    return (zlib.crc32(path.read_bytes()) & 0xFFFFFFFF) == info.CRC


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--metadata", type=Path, default=ROOT / "data/raw/Metadata_All_Samples.xlsx")
    ap.add_argument("--index", type=Path, default=ROOT / "data/processed/index.json")
    ap.add_argument("--source", type=Path, default=ROOT / "data/source.json")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/other_sem/raw")
    ap.add_argument("--out", type=Path, default=ROOT / "results/other_sem")
    ap.add_argument("--budget-bytes", type=float, default=1.5e9)
    ap.add_argument("--min-free-gb", type=float, default=8.0)
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args(argv)

    min_free = args.min_free_gb * GB
    free0 = free_bytes(args.raw)
    print(f"free space at {args.raw.anchor or args.raw}: {free0 / GB:.2f} GB")
    if free0 < min_free:
        raise SystemExit(f"stop: {free0 / GB:.2f} GB free < {args.min_free_gb} GB")

    sel = select(args.metadata, args.index)
    args.out.mkdir(parents=True, exist_ok=True)
    source = json.loads(args.source.read_text())
    remote = SmallChunkReader(source["url"])
    if remote.size != source["archive_bytes"]:
        raise SystemExit(f"unexpected archive size {remote.size} != {source['archive_bytes']}")

    rows_sel, downloads = [], []
    # Budget counts every earlier fetch run recorded in fetch_log.json (a re-run only verifies).
    log_path = args.out / "fetch_log.json"
    runs = []
    if log_path.exists():
        old = json.loads(log_path.read_text())
        runs = old["runs"] if "runs" in old else [old]
    prior = sum(int(r.get("bytes_received_total", 0)) for r in runs)
    log = {"budget_bytes": args.budget_bytes, "min_free_gb": args.min_free_gb,
           "free_gb_start": round(free0 / GB, 3), "tiers": {}}
    with zipfile.ZipFile(remote) as z:
        names = set(z.namelist())
        print(f"central directory: {len(names)} members, {remote.bytes_received / 2**20:.2f} MiB received so far")
        for _, r in sel.iterrows():
            fid = int(r["file_id"])
            present = all(m in names for _, m in members_of(fid))
            sizes = {k: (z.getinfo(m).compress_size, z.getinfo(m).file_size) for k, m in members_of(fid) if m in names}
            rows_sel.append({
                "file_id": fid, "tier": int(r["tier"]), "sem": r["SEM"], "detector": r["Detector"],
                "voltage": int(r["Voltage"]), "dwell_s": float(r["Dwell Time"]),
                "dwell_cat": r["Dwell Time cat"], "magnification": int(r["Magnification"]),
                "pixel_size_m": float(r["Pixel Size"]), "specimen": r["Sample"], "kind": r["Kind"],
                "etching": r["Etching"], "roi": r["roi"], "in_archive": present,
                "image_bytes": sizes.get("image", (None, None))[1],
                "mask_bytes": sizes.get("mask", (None, None))[1],
            })
        pd.DataFrame(rows_sel).to_csv(args.out / "selection.csv", index=False)
        sel_df = pd.DataFrame(rows_sel)
        write_manifest(sel_df, nanolab_pixel_size(args.metadata, args.index), args.out)

        # Estimate per tier: compressed bytes + local header + read-ahead slack per member.
        def tier_plan(tier):
            plan = []
            for _, r in sel_df[(sel_df.tier == tier) & sel_df.in_archive].iterrows():
                for kind, m in members_of(int(r.file_id)):
                    info = z.getinfo(m)
                    target = target_of(args.raw, kind, int(r.file_id))
                    plan.append((r, kind, m, info, target, crc_ok(target, info)))
            return plan

        for tier, dets in TIERS:
            plan = tier_plan(tier)
            need = sum(info.compress_size + 30 + len(m) + SmallChunkReader.min_chunk
                       for _, _, m, info, _, done in plan if not done)
            total = sum(info.compress_size for *_, info, _, _ in plan)
            missing = sel_df[(sel_df.tier == tier) & ~sel_df.in_archive].file_id.tolist()
            by = (sel_df[sel_df.tier == tier].groupby(["sem", "detector"]).agg(
                n=("file_id", "size"), in_archive=("in_archive", "sum"),
                image_mb=("image_bytes", lambda s: s.sum() / 1e6),
                mask_mb=("mask_bytes", lambda s: s.sum() / 1e6)))
            print(f"\ntier {tier} {dets}: {len(plan)} members, {total / 1e6:.1f} MB in archive, "
                  f"{need / 1e6:.1f} MB still to transfer (estimate incl. slack); not in archive: {missing}")
            print(by.round(1).to_string())
            fits = prior + remote.bytes_received + need <= args.budget_bytes
            log["tiers"][str(tier)] = {"detectors": list(dets), "members": len(plan),
                                       "archive_bytes": total, "estimate_to_transfer": need,
                                       "not_in_archive": missing, "fits_budget": bool(fits)}
            if args.list_only:
                continue
            if not fits:
                print(f"tier {tier}: does not fit the budget "
                      f"({(prior + remote.bytes_received + need) / 1e6:.0f} > {args.budget_bytes / 1e6:.0f} MB); skipped")
                log["tiers"][str(tier)]["fetched"] = False
                continue
            for i, (r, kind, m, info, target, done) in enumerate(plan, 1):
                fetched_now = False
                if not done:
                    if prior + remote.bytes_received + info.compress_size + 30 + len(m) + SmallChunkReader.min_chunk > args.budget_bytes:
                        raise SystemExit("stop: budget would be exceeded")
                    if free_bytes(args.raw) - info.file_size < min_free:
                        raise SystemExit(f"stop: free space would fall below {args.min_free_gb} GB")
                    payload = z.read(info)  # zipfile checks CRC32
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tmp = target.with_name(target.name + ".part")
                    tmp.write_bytes(payload)
                    tmp.replace(target)
                    fetched_now = True
                else:
                    payload = target.read_bytes()
                downloads.append({
                    "member": m, "file_id": int(r.file_id), "kind": kind, "tier": tier,
                    "sem": r["sem"], "detector": r.detector, "voltage": int(r.voltage), "roi": r.roi,
                    "bytes": info.file_size, "compressed_bytes": info.compress_size,
                    "zip_crc32": f"{info.CRC:08x}", "sha256": hashlib.sha256(payload).hexdigest(),
                    "local_path": target.relative_to(ROOT).as_posix(), "fetched_now": fetched_now,
                })
                print(f"[tier {tier} {i}/{len(plan)}] {m} {info.file_size / 1e6:.2f} MB "
                      f"{'fetched' if fetched_now else 'already present'}; "
                      f"received {remote.bytes_received / 1e6:.1f} MB", flush=True)
            log["tiers"][str(tier)]["fetched"] = True
            pd.DataFrame(downloads).to_csv(args.out / "downloads.csv", index=False)

    log["bytes_received_total"] = remote.bytes_received
    log["free_gb_end"] = round(free_bytes(args.raw) / GB, 3)
    log["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if not args.list_only:
        pd.DataFrame(downloads).to_csv(args.out / "downloads.csv", index=False)
        runs.append(log)
        log_path.write_text(json.dumps({"runs": runs, "bytes_received_all_runs": prior + remote.bytes_received,
                                        "note": "list-only passes (central directory, about 0.15 MB each) are not logged"},
                                       indent=2) + "\n")
        print(f"\n{len(downloads)} files recorded; {sum(d['bytes'] for d in downloads) / 1e6:.1f} MB on disk; "
              f"{remote.bytes_received / 1e6:.1f} MB received this run")
    else:
        print(f"\nlist only: {remote.bytes_received / 1e6:.2f} MB received")
    return 0


if __name__ == "__main__":
    sys.exit(main())
