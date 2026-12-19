"""Web app server. Contract: INTERFACES.md. Extra, optional fields are listed in server/README.md."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config, files, frameset, jobs, maps, pipeline, runs_api, sem_api
from .frameset import FrameSetError
from .params import DETECTORS, PARAMS, validate_params

log = logging.getLogger("uvicorn.error")
# Cache policy, in one place (cache_policy below): a reload always shows the latest data.
#   /assets/*  (client build, file names carry a content hash)  immutable, kept for a year
#   other /api JSON                                             no-store, never cached
#   everything else (the page, job and run files, previews)     no-cache: the browser asks again every time and gets
#                                                               304 Not Modified (no body) when nothing changed
# A route may set its own Cache-Control (files of a run still in progress: no-store); the policy then leaves it.
NO_CACHE = {"Cache-Control": "no-cache"}


def _error(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    jobs.cleanup(config.JOB_TTL_HOURS)
    pool_cls = ProcessPoolExecutor if config.JOB_EXECUTOR == "process" else ThreadPoolExecutor
    app.state.pool = pool_cls(max_workers=config.JOB_WORKERS)
    runs_api.recover_interrupted()

    async def sweeper():
        while True:
            await asyncio.sleep(600)
            await asyncio.to_thread(jobs.cleanup, config.JOB_TTL_HOURS)

    task = asyncio.create_task(sweeper())
    yield
    task.cancel()
    app.state.pool.shutdown(wait=False, cancel_futures=True)
    runs_api.shutdown_bench_pool(app)


app = FastAPI(title="Hackathon 3.23 web app server", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.middleware("http")
async def cache_policy(request: Request, call_next):
    resp = await call_next(request)
    if "cache-control" not in resp.headers:
        path = request.url.path
        if path.startswith("/assets/"):
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif path.startswith("/api/") and resp.headers.get("content-type", "").startswith("application/json"):
            resp.headers["Cache-Control"] = "no-store"
        else:
            resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.exception_handler(HTTPException)
async def http_error(_: Request, exc: HTTPException):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    first = exc.errors()[0]
    return JSONResponse({"error": f"bad request: {first['msg']} ({'.'.join(str(x) for x in first['loc'])})"}, status_code=400)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.error("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse({"error": f"The server hit an unexpected problem ({type(exc).__name__}). Try again; if it "
                                  f"keeps happening, the server log has the details."}, status_code=500)


def _stem(filename: str | None) -> str | None:
    name = (filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[0] or None


def _submit(request: Request, kind: str, detector: str, params: dict, source: dict, job_id: str) -> str:
    state, created = jobs.create(job_id, kind, detector, params, source)
    if created:
        request.app.state.pool.submit(pipeline.run_job, job_id)
    return job_id


app.include_router(runs_api.router)  # bench routes, see docs/decisions/0003
app.include_router(sem_api.router)   # Connect to GeminiSEM: acquisitions on the microscope


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/params/{kind}")
def params_schema(kind: str):
    if kind not in PARAMS:
        raise _error(404, f"unknown kind: {kind}")
    return {"kind": kind, "detectors": list(DETECTORS), "params": PARAMS[kind]}


@app.get("/api/examples")
def examples():
    return {"examples": [{"name": n, "kind": e["kind"]} for n, e in pipeline.EXAMPLES.items()]}


@app.post("/api/examples/{name}/run")
def run_example(name: str, request: Request):
    ex = pipeline.EXAMPLES.get(name)
    if ex is None:
        raise _error(404, f"unknown example: {name}")
    params = validate_params(ex["kind"], {})
    real = pipeline._example_input({"kind": ex["kind"]})   # a real stack: its path and age are part of the id
    stamp = pipeline.example_stamp(real) if real else "mock"
    job_id = jobs.make_id("example", name, json.dumps(params, sort_keys=True), stamp)
    return {"job_id": _submit(request, ex["kind"], "il", params, {"type": "example", "name": name}, job_id)}


@app.post("/api/jobs")
async def create_job(request: Request, kind: str = Form(...), file: UploadFile = File(...),
                     params: str = Form("{}"), detector: str = Form("il")):
    if kind not in PARAMS:
        raise _error(400, "kind must be s2 or s3")
    if detector not in DETECTORS:
        raise _error(400, f"detector must be one of: {', '.join(DETECTORS)}")
    try:
        raw = json.loads(params)
        if not isinstance(raw, dict):
            raise ValueError("params must be a JSON object")
        clean = validate_params(kind, raw)
    except json.JSONDecodeError:
        raise _error(400, "params is not valid JSON")
    except ValueError as e:
        raise _error(400, str(e))

    # Stream the upload to a temporary file, hashing as we go. The hash decides the job id.
    config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = config.JOBS_DIR / f"upload-{uuid.uuid4().hex[:12]}.tmp"
    limit, size, h = config.MAX_UPLOAD_MB * 1024 * 1024, 0, hashlib.sha256()
    try:
        with open(tmp, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise _error(413, f"The zip is larger than the {config.MAX_UPLOAD_MB} MB upload limit. Leave out "
                                      f"files the reconstruction does not need (truth maps, previews) or use fewer frames.")
                h.update(chunk)
                out.write(chunk)
        if size == 0:
            raise _error(400, "The uploaded file is empty. Choose the zip again.")
        if not zipfile.is_zipfile(tmp):
            raise _error(400, f"'{file.filename}' is not a zip archive. Zip the folder that holds the frames and "
                              f"their metadata file, and upload the .zip.")
        try:
            with zipfile.ZipFile(tmp) as zf:
                pipeline.check_zip(zf)
                meta = frameset.from_zip(zf, kind)   # the metadata file is found by its content, any name
                frameset.check(meta, kind, [i.filename for i in zf.infolist() if not i.is_dir()])
        except FrameSetError as e:
            raise _error(400, str(e))
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error):
            raise _error(400, "The zip is damaged or uses a compression this server cannot read. Create it again "
                              "as a normal .zip and upload it once more.")

        job_id = jobs.make_id("upload", h.hexdigest(), kind, detector, json.dumps(clean, sort_keys=True))
        state, created = jobs.create(job_id, kind, detector, clean, {"type": "upload", "size": size, "task": meta.get("task"), "label": meta.get("label") or _stem(file.filename),
                                       "n_frames": len(meta["frames"]), "meta_file": meta.get("meta_file")})
        if created:
            tmp.replace(jobs.job_dir(job_id) / "input.zip")
            request.app.state.pool.submit(pipeline.run_job, job_id)
        return {"job_id": job_id}
    finally:
        tmp.unlink(missing_ok=True)


@app.post("/api/inspect")
def inspect(body: dict = Body(...)):
    """Check a frame set before it is uploaded. The client sends what it read from the zip: the names of all
    entries and the text of the JSON files. The answer is the metadata the server would use, or a 400 that says
    what is wrong. One implementation (app/frameset.py) decides for the check and for the upload."""
    kind, names, texts = body.get("kind"), body.get("names"), body.get("json")
    if kind not in PARAMS:
        raise _error(400, "kind must be s2 or s3")
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names) or not isinstance(texts, dict):
        raise _error(400, "bad request: names must be a list of file names and json an object of file texts")
    try:
        meta = frameset.resolve(names, lambda n: texts[n], kind)
        frameset.check(meta, kind, names)
    except FrameSetError as e:
        raise _error(400, str(e))
    return {"meta": meta}


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": jobs.list_all()}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    state = jobs.read(job_id) if job_id.isalnum() else None
    if state is None:
        raise _error(404, f"unknown job: {job_id}")
    pub = jobs.public(state)
    if state["status"] == "done" and state["kind"] == "s2" and "height_um.npy" in state.get("files", []):
        out = jobs.job_dir(job_id) / "out"
        r = {"height_um": maps.range_of(out / "height_um.npy", 4), "wd_mm": maps.range_of(out / "focus_wd_mm.npy", 6),
             "wd_levels": maps.wd_legend(out / "focus_wd_mm.npy", maps.frame_wds_of_job(out)) if (out / "focus_wd_mm.npy").is_file() else None}
        pub = {**pub, "color_ranges": {k: v for k, v in r.items() if v}}
    return pub


def _done_s2_out(job_id: str):
    state = jobs.read(job_id) if job_id.isalnum() else None
    if state is None:
        raise _error(404, f"unknown job: {job_id}")
    if state["status"] != "done" or "height_um.npy" not in state.get("files", []):
        raise _error(404, f"job {job_id} has no per-pixel maps")
    return jobs.job_dir(job_id) / "out"


@app.get("/api/jobs/{job_id}/wd_preview.png")
def job_wd_preview(job_id: str, request: Request):
    out = _done_s2_out(job_id)
    png = maps.wd_preview_png(out, maps.frame_wds_of_job(out))
    if png is None:
        raise _error(404, "this job has no working-distance map")
    return files.send(request, png, NO_CACHE)


@app.get("/api/jobs/{job_id}/pixel")
def job_pixel(job_id: str, x: int, y: int):
    v = maps.pixel(_done_s2_out(job_id), x, y)
    if v is None:
        raise _error(400, "that pixel is outside the map")
    return v


@app.get("/api/jobs/{job_id}/files/{name}")
def job_file(job_id: str, name: str, request: Request):
    state = jobs.read(job_id) if job_id.isalnum() else None
    if state is None:
        raise _error(404, f"unknown job: {job_id}")
    if state["status"] != "done" or name not in state["files"]:  # only names we listed, so no path tricks
        raise _error(404, f"no file {name} in job {job_id}")
    if name == "height_preview.png" and state["kind"] == "s2":   # the server's colours, old jobs included
        png = maps.height_preview_png(jobs.job_dir(job_id) / "out")
        if png is not None:
            return files.send(request, png, NO_CACHE)
    return files.send(request, jobs.job_dir(job_id) / "out" / name, NO_CACHE)


_dist = config.REPO_ROOT / "client" / "dist"
if _dist.is_dir():  # the built client, if there is one: one process serves everything
    app.mount("/", StaticFiles(directory=_dist, html=True), name="client")
