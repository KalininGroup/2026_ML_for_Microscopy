"""What a worker process runs for one job. Uses the real reconstruction code when it exists, else the mock."""
from __future__ import annotations

import importlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from . import config, frameset, jobs, maps, mock
from .frameset import FrameSetError
from .ply import decimate_to, read_ply, write_ply

EXAMPLES = {
    "tin_balls_s2": {"kind": "s2", "seed": 3},
    "spheres_s3": {"kind": "s3", "seed": 3},
}


MAX_UNZIPPED_MB = 4096   # a zip that unpacks to more than this is refused


def check_zip(zf: zipfile.ZipFile) -> None:
    """Refuse a zip we cannot or should not unpack, with a message for the user."""
    infos = zf.infolist()
    if any(i.flag_bits & 0x1 for i in infos):
        raise FrameSetError("The zip is password-protected. Zip the frame set again without a password.")
    total = sum(i.file_size for i in infos)
    if total > MAX_UNZIPPED_MB * 1024 * 1024:
        raise FrameSetError(f"The zip unpacks to {total / 1024 ** 3:.1f} GB, more than the {MAX_UNZIPPED_MB // 1024} GB "
                            f"limit. Upload one frame set per zip.")


def safe_extract(zip_path: Path, dest: Path, kind: str | None = None) -> dict:
    """Extract a frame set and return its metadata (frameset.resolve; file names relative to dest). Only the
    metadata and the frames it names are unpacked. Refuses paths that would leave dest."""
    dest = dest.resolve()
    try:
        with zipfile.ZipFile(zip_path) as zf:
            check_zip(zf)
            meta = frameset.from_zip(zf, kind)
            names = [i.filename for i in zf.infolist() if not i.is_dir()]
            if kind:
                frameset.check(meta, kind, names)
            need = {n for f in meta["frames"] for n in (f.get("files") or [f["file"]])}
            for n in need:
                if not (dest / n).resolve().is_relative_to(dest):
                    raise FrameSetError("The zip contains an unsafe path.")
            zf.extractall(dest, members=sorted(need))
    except zipfile.BadZipFile:
        raise FrameSetError("The zip is damaged and cannot be unpacked. Create it again and upload it once more.")
    return meta


def _import_reconstruction(name: str):
    """Import reconstruction.s2 or .s3 from the repo root. None if it does not exist yet."""
    root = str(config.REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        return importlib.import_module(f"reconstruction.{name}")
    except ModuleNotFoundError as e:
        if e.name and e.name.split(".")[0] == "reconstruction" and e.name.endswith(("reconstruction", name)):
            return None
        raise


def _load_frames(root: Path, meta: dict):
    """The frames as uint8 arrays, in the order of meta["frames"]. A frame of a segmented detector (several files)
    is the mean of its segments."""
    from PIL import Image, UnidentifiedImageError
    out, first = [], None
    for i, f in enumerate(meta["frames"]):
        parts = []
        for name in f.get("files") or [f["file"]]:
            try:
                with Image.open(root / name) as im:
                    a = np.array(im.convert("L"))
            except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as e:
                raise FrameSetError(f"Frame {i + 1} ('{name}') cannot be read as an image. The file may be damaged "
                                    f"or not a real PNG/JPEG.") from e
            if first is None:
                first = (name, a.shape)
            if a.shape != first[1]:
                raise FrameSetError(f"Frame {i + 1} ('{name}') is {a.shape[1]} x {a.shape[0]} px, but '{first[0]}' "
                                    f"is {first[1][1]} x {first[1][0]} px. All frames of a set must have the same size.")
            parts.append(a)
        out.append(parts[0] if len(parts) == 1 else np.mean(parts, axis=0).round().astype(np.uint8))
    return out


def _example_input(state) -> Path | None:
    """The frame folder of a real example (EXAMPLE_S2_DIR), or None: the example is then a mock."""
    if state["kind"] != "s2" or not config.EXAMPLE_S2_DIR:
        return None
    d = Path(config.EXAMPLE_S2_DIR)
    try:
        return d if d.is_dir() and frameset.from_dir(d, "s2") else None
    except FrameSetError:
        return None


def example_stamp(d: Path) -> str:
    """Changes when the example folder's metadata changes, so the example job is recomputed."""
    newest = max((p.stat().st_mtime for p in d.rglob("*.json")), default=0)
    return f"{d}:{newest}"


def _run_s2(state, out: Path, input_root: Path | None, meta: dict | None, timings: dict) -> tuple[bool, list]:
    from PIL import Image
    seed = EXAMPLES.get(state["source"].get("name"), {}).get("seed", 3)
    mod = _import_reconstruction("s2") if input_root else None
    if mod is None:
        size = (2048, 1536)
        if meta:
            size = tuple(meta.get("image_size", size))
        t = time.perf_counter()
        files = mock.write_s2(out, size=size, seed=seed)
        timings["reconstruct_s"] = round(time.perf_counter() - t, 3)
        return True, files
    t = time.perf_counter()
    frames = _load_frames(input_root, meta)
    timings["load_s"] = round(time.perf_counter() - t, 3)
    t = time.perf_counter()
    res = mod.reconstruct(frames, meta, state.get("params"))   # the names are those of reconstruction.s2.PARAMS
    timings["reconstruct_s"] = round(time.perf_counter() - t, 3)
    Image.fromarray(res["image"]).save(out / "all_in_focus.png", compress_level=1)
    Image.fromarray(maps.height_rgb(res["height_um"])).save(out / "height_preview.png", compress_level=1)
    np.save(out / "height_um.npy", res["height_um"])
    np.save(out / "focus_wd_mm.npy", res["focus_wd_mm"])
    (out / "frame_wds.json").write_text(json.dumps([f["wd_mm"] for f in meta["frames"]]))   # for the legend
    return False, ["all_in_focus.png", "height_preview.png", "height_um.npy", "focus_wd_mm.npy"]


def _run_s3(state, out: Path, input_root: Path | None, meta: dict | None, timings: dict) -> tuple[bool, list]:
    seed = EXAMPLES.get(state["source"].get("name"), {}).get("seed", 3)
    lod = state["params"]["lod_faces"]
    mod = _import_reconstruction("s3") if input_root else None
    if mod is None:
        t = time.perf_counter()
        files = mock.write_s3(out, seed=seed, lod_faces=lod)
        timings["reconstruct_s"] = round(time.perf_counter() - t, 3)
        return True, files
    t = time.perf_counter()
    frames = _load_frames(input_root, meta)
    timings["load_s"] = round(time.perf_counter() - t, 3)
    t = time.perf_counter()
    mod.reconstruct(frames, meta, str(out / "model.ply"))
    timings["reconstruct_s"] = round(time.perf_counter() - t, 3)
    files = ["model.ply"]
    t = time.perf_counter()
    try:
        V, F = read_ply(out / "model.ply")
        V2, F2 = decimate_to(V, F, lod)
        write_ply(out / "model_lod.ply", V2, F2)
        files.append("model_lod.ply")
    except ValueError:
        pass  # a PLY we cannot read: the viewer falls back to model.ply
    timings["lod_s"] = round(time.perf_counter() - t, 3)
    return False, files


def _job_error(e: Exception) -> str:
    """The failure as the user sees it. A problem with the frame set is already a full sentence."""
    if isinstance(e, FrameSetError):
        return str(e)
    if isinstance(e, MemoryError):
        return "The server ran out of memory on this frame set. Use fewer or smaller frames, or try again later."
    return f"The reconstruction failed: {e} ({type(e).__name__}). The details are in the server log."


def run_job(job_id: str) -> None:
    """Entry point for the worker pool. Never raises: a failure is written into job.json."""
    state = jobs.read(job_id)
    if state is None:
        return
    timings = state.get("timings", {})
    try:
        state.update(status="running", started=jobs.now_iso())
        jobs.write(job_id, state)
        d = jobs.job_dir(job_id)
        out = d / "out"
        out.mkdir(exist_ok=True)
        input_root = meta = None
        if state["source"]["type"] == "upload":
            t = time.perf_counter()
            input_root = d / "input"
            meta = safe_extract(d / "input.zip", input_root, state["kind"])
            timings["extract_s"] = round(time.perf_counter() - t, 3)
        elif state["source"]["type"] == "example":
            input_root = _example_input(state)
            if input_root:
                meta = frameset.from_dir(input_root, state["kind"])
                frameset.check(meta, state["kind"], [p.relative_to(input_root).as_posix() for p in input_root.rglob("*") if p.is_file()])
        run = _run_s2 if state["kind"] == "s2" else _run_s3
        t0 = time.perf_counter()
        is_mock, files = run(state, out, input_root, meta, timings)
        timings["total_s"] = round(time.perf_counter() - t0, 3)
        state.update(status="done", mock=is_mock, files=files, timings=timings, finished=jobs.now_iso())
        if state["source"]["type"] == "upload":
            shutil.rmtree(d / "input", ignore_errors=True)  # keep disk use down: the zip stays, frames go
    except Exception as e:  # noqa: BLE001 - the user gets the message, the log gets the rest
        import traceback
        traceback.print_exc()
        state.update(status="failed", error=_job_error(e), timings=timings)
    jobs.write(job_id, state)
