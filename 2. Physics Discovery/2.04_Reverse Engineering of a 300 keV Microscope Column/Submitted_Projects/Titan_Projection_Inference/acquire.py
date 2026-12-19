"""Execute an experimental plan and store camera images plus their metadata.

The runner uses only the public oracle API. It never reads hidden truth. Images
are written as .npy files and a manifest.json links every image to its setting,
command state and acquisition parameters.

Example:

    source activate.sh
    python acquire.py --plan outputs/design_L1_rich.json \\
        --output outputs/run_L1_seed3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from design import prepare_setting, validate_plan

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SCHEMA_VERSION = 1


def plan_digest(plan: dict) -> str:
    payload = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    temporary.replace(path)


def _save_image(image: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, image)
    temporary.replace(path)


def make_column(plan: dict, backend: str, seed: int | None, host: str, port: int) -> Any:
    if backend == "server":
        from mlm3.column_oracle.client import ColumnClient
        return ColumnClient(host=host, port=port)
    from mlm3.column_oracle import ColumnOracle
    return ColumnOracle(plan["level"], seed=seed if seed is not None else 3)


def server_identity(column: Any, expected_level: str) -> dict:
    """Read the public identity of the evaluation server.

    ``info()`` belongs to the public API of the official harness: it reports
    the level, the seed, the acquisition budget, the acquisitions already used
    and the camera.  The seed of the hidden column is *not* known to the
    solution -- it is the seed the organisers started the server with -- so it
    has to be read back from the server for the manifest, the fit document and
    the submission to agree with the scorer.
    """
    info = column.info()
    level = str(info.get("level", "")).upper()
    if level != str(expected_level).upper():
        raise RuntimeError(
            f"the server runs level {level!r} but the plan is for {expected_level!r}")
    if info.get("seed") is None:
        raise RuntimeError("the server did not report a seed")
    return {
        "level": level,
        "seed": int(info["seed"]),
        "budget": info.get("budget"),
        "acquisitions": info.get("acquisitions"),
        "camera": info.get("camera"),
    }


def _prepare_manifest(path: Path, plan: dict, digest: str, overwrite: bool) -> dict:
    if path.exists():
        if overwrite:
            shutil.rmtree(path)
        elif not path.joinpath("manifest.json").exists():
            raise RuntimeError(f"output directory exists without a manifest: {path}")

    manifest_path = path / "manifest.json"
    if manifest_path.exists() and not overwrite:
        old = json.loads(manifest_path.read_text())
        if old.get("plan_digest") != digest:
            raise RuntimeError(
                f"manifest belongs to a different plan ({plan_digest(plan)} != {old.get('plan_digest')}); "
                "use --overwrite to start again"
            )
        return old
    return {
        "schema_version": SCHEMA_VERSION,
        "plan_file": None,
        "plan_digest": digest,
        "level": plan["level"],
        "backend": None,
        "seed": None,
        "status": "running",
        "started_at": _utc_now(),
        "completed_at": None,
        "processed_settings": 0,
        "acquired_this_run": 0,
        "images": [],
    }


def _record_for_image(manifest: dict, shot_id: str) -> dict | None:
    return next((r for r in manifest["images"] if r["shot_id"] == shot_id), None)


def run_plan(column: Any, plan: dict, output_dir: str | Path, *,
             plan_file: str | Path | None = None, backend: str = "local",
             seed: int | None = None, overwrite: bool = False,
             limit_settings: int | None = None, quiet: bool = False,
             server_info: dict | None = None) -> dict:
    """Apply and acquire a plan. Returns the manifest of this invocation.

    When the run acquires nothing, the manifest *file* is left byte for byte
    as it was found (see ``original_bytes`` above); what is returned then
    describes this invocation.
    """
    validate_plan(plan)
    output_dir = Path(output_dir)
    digest = plan_digest(plan)
    manifest = _prepare_manifest(output_dir, plan, digest, overwrite)
    manifest_path = output_dir / "manifest.json"
    # Keep the bytes and the image list of the manifest we found: a resume that
    # acquires nothing must leave the file *byte for byte* alone.  The manifest
    # hash is part of the provenance of the research artifacts, and a timestamp
    # must not be enough to invalidate it.
    original_bytes = manifest_path.read_bytes() if manifest_path.exists() else None
    original_images = list(manifest.get("images", []))
    original_status = manifest.get("status")

    if backend == "server":
        identity = dict(server_info) if server_info else server_identity(column, plan["level"])
        resolved_seed: int | None = int(identity["seed"])
    else:
        identity = None
        resolved_seed = seed

    known = {r["shot_id"]: r for r in manifest["images"]}
    settings = plan["settings"]
    if limit_settings is not None:
        settings = settings[:max(0, limit_settings)]

    if identity and identity.get("budget") is not None:
        budget = int(identity["budget"])
        used = int(identity.get("acquisitions") or 0)
        remaining = 0
        for setting in settings:
            for shot in setting["acquisitions"]:
                previous = known.get(shot["id"])
                image_path = output_dir / "images" / f"{shot['id']}.npy"
                if previous is not None and previous.get("status") == "completed" and image_path.exists():
                    continue
                remaining += 1
        if used + remaining > budget:
            raise RuntimeError(
                f"the plan needs {remaining} more acquisitions but the server budget is {budget} "
                f"({used} already used)")

    manifest.update({
        "plan_file": str(Path(plan_file).resolve()) if plan_file else None,
        "plan_digest": digest,
        "level": plan["level"],
        "backend": backend,
        "seed": resolved_seed,
        "server_info": identity,
        "status": "running",
        "started_at": manifest.get("started_at") or _utc_now(),
    })
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    manifest["images"] = []
    acquired_this_run = 0
    processed_settings = 0

    keep_original = False
    try:
        for setting in settings:
            prepare_setting(column, setting)
            processed_settings += 1
            for shot in setting["acquisitions"]:
                previous = known.get(shot["id"])
                relative = Path("images") / f"{shot['id']}.npy"
                image_path = output_dir / relative
                if previous is not None and previous.get("status") == "completed" and image_path.exists():
                    manifest["images"].append(previous)
                    continue

                column.set_specimen(bool(shot["specimen"]))
                column.set_ht_offset(float(shot["ht_offset_V"]))
                result = column.acquire(
                    exposure_s=float(shot["exposure_s"]),
                    binning=int(shot["binning"]),
                )
                _save_image(result["image"], image_path)
                acquired_this_run += 1
                state = column.state()
                record = {
                    "shot_id": shot["id"],
                    "setting_id": setting["id"],
                    "kind": setting["kind"],
                    "label": setting["label"],
                    "status": "completed",
                    "path": relative.as_posix(),
                    "commands": setting["commands"],
                    "specimen": bool(shot["specimen"]),
                    "ht_offset_V": float(shot["ht_offset_V"]),
                    "exposure_s": float(shot["exposure_s"]),
                    "binning": int(shot["binning"]),
                    "pixel_size_m": float(result["pixel_size_m"]),
                    "beam_current_A": float(result["beam_current_A"]),
                    "electrons": float(result["electrons"]),
                    "image_shape": list(result["image"].shape),
                    "image_sum": int(np.asarray(result["image"]).sum()),
                    "oracle_acquisitions": int(state["acquisitions"]),
                    "acquired_at": _utc_now(),
                }
                manifest["images"].append(record)
                _atomic_json(manifest, manifest_path)
                if not quiet:
                    print(
                        f"[{len(manifest['images'])}/{plan['n_acquisitions']}] "
                        f"{setting['id']} / {shot['id']} -> {relative} "
                        f"({record['image_sum']} counts)"
                    )
        manifest["processed_settings"] = processed_settings
        manifest["acquired_this_run"] = acquired_this_run
        manifest["status"] = "completed" if len(manifest["images"]) == plan["n_acquisitions"] else "partial"
    except BaseException:
        manifest["processed_settings"] = processed_settings
        manifest["acquired_this_run"] = acquired_this_run
        manifest["status"] = "interrupted"
        raise
    finally:
        unchanged = (acquired_this_run == 0
                     and original_bytes is not None
                     and manifest["images"] == original_images
                     and original_status == "completed"
                     and manifest.get("status") == "completed")
        if unchanged:
            keep_original = True
        else:
            manifest["completed_at"] = _utc_now()
            _atomic_json(manifest, manifest_path)
    if keep_original:
        # Nothing was acquired and the run is complete: the manifest on disk is
        # still the right one, unchanged.  What is returned describes *this*
        # invocation (``acquired_this_run`` = 0), the file keeps describing the
        # acquisition that actually took the images.
        return manifest
    return manifest


def dry_run(plan: dict, limit_settings: int | None = None) -> dict:
    settings = plan["settings"] if limit_settings is None else plan["settings"][:limit_settings]
    return {
        "level": plan["level"],
        "settings": len(settings),
        "acquisitions": sum(len(s["acquisitions"]) for s in settings),
        "total_settings": plan["n_settings"],
        "total_acquisitions": plan["n_acquisitions"],
        "plan_digest": plan_digest(plan),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backend", choices=("local", "server"), default="local")
    parser.add_argument("--seed", type=int, default=3,
                        help="practice seed for the local oracle; with --backend server the "
                             "seed is read from the server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--limit-settings", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-identity", action="store_true",
                        help="print the seed reported by the evaluation server and exit")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    plan = json.loads(args.plan.read_text())
    validate_plan(plan)
    if args.dry_run:
        print(json.dumps(dry_run(plan, args.limit_settings), indent=2))
        return
    if args.print_identity:
        if args.backend != "server":
            raise SystemExit("--print-identity needs --backend server")
        column = make_column(plan, args.backend, args.seed, args.host, args.port)
        print(server_identity(column, plan["level"])["seed"])
        return

    column = make_column(plan, args.backend, args.seed, args.host, args.port)
    identity = None
    resolved_seed = args.seed if args.backend == "local" else None
    if args.backend == "server":
        identity = server_identity(column, plan["level"])
        resolved_seed = int(identity["seed"])

    if args.output:
        output = args.output
    else:
        output = OUTPUT_DIR / f"run_{plan['level']}_seed{resolved_seed}"
    manifest = run_plan(
        column, plan, output, plan_file=args.plan, backend=args.backend,
        seed=resolved_seed, overwrite=args.overwrite,
        limit_settings=args.limit_settings, quiet=args.quiet, server_info=identity,
    )
    print(
        f"Manifest: {output / 'manifest.json'} "
        f"({manifest['status']}; {len(manifest['images'])}/{plan['n_acquisitions']} images)"
    )


if __name__ == "__main__":
    main()
