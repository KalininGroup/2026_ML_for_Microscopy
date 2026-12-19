# Server

Backend of the web app. It follows the API in `INTERFACES.md`. Until the real reconstruction code exists it returns
**mock** results (synthetic, labelled `"mock": true` in the job status), so the client can be built now.

Owner: backend (Nemanja). Client: `client/` (frontend role). Nobody edits the other's folder.

## Run it

```sh
cd server
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip
.venv/bin/uvicorn app.main:app --port 8000 --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API page. Run the tests with `.venv/bin/python -m pytest`
(Windows: `.venv\Scripts\python -m pytest`).

For the client dev server on another port, set `CORS_ORIGINS` (default allows `localhost:5173` and `localhost:3000`).
If `client/dist` exists, the server also serves it at `/`.

## What the client can do

| Screen in the sketches | Calls |
|---|---|
| Choose S2 or S3, upload a frame set | `POST /api/inspect` (check before upload), `POST /api/jobs` (multipart: `kind`, `file`) |
| Try a built-in example | `GET /api/examples`, `POST /api/examples/{name}/run` |
| Parameters box (reconstruction) | `GET /api/params/{kind}` gives names, defaults, ranges and labels. Send them as `params` (a JSON string) |
| Detector selector (IL, SE, both) | `detector` form field: `il`, `se` or `both` (default `il`) |
| Wait for the result | poll `GET /api/jobs/{job_id}` every 500 ms to 1 s until `done` or `failed` |
| S2: two maps | `all_in_focus.png` and `height_preview.png` |
| S3: live 3D viewer | load `model_lod.ply` first (fast), then `model.ply` (full) |

`GET /api/jobs/{job_id}/files/{name}` is the only way to get a file. Files:

- S2: `all_in_focus.png`, `height_preview.png`, `height_um.npy`, `focus_wd_mm.npy`
- S3: `model.ply` (full), `model_lod.ply` (preview, about 150 000 faces by default)

## Beyond the contract (proposed, see `docs/decisions/0002-webapp-backend.md`)

All of these are optional and additive. A client that follows only `INTERFACES.md` still works.

- `POST /api/jobs` takes optional `params` (JSON string) and `detector`.
- Job status has extra fields: `mock`, `params`, `detector`, `kind`, `job_id`, `timings`.
- `GET /api/params/{kind}`.
- S3 adds `model_lod.ply`.

## Connect to GeminiSEM

The S2 and S3 screens have a "Connect to GeminiSEM" button: pick a sample and a challenge preset, the server records
the frames on the microscope and sends them to the same analysis as an upload. Routes in `app/sem_api.py`:
`GET /api/sem/status`, `GET /api/sem/samples?stage=`, `GET /api/sem/presets?stage=`, `POST /api/sem/acquire`,
`POST /api/runs/{id}/cancel`.

- **The browser never talks to the microscope.** The server does, through `bench/backends.py`: the EDMORE twin over
  its SmartSEM API (`SEM_HOST`, `SEM_PORT`, default `127.0.0.1:8400`) or the harness (`SEM_BACKEND=harness`). There
  is no fallback from one to the other.
- **An acquisition is a bench run.** Same record (`run.json` with the preset, sample, seed, parameters and
  microscope), same `frames/`, `trace.jsonl` and `meta.json` with per-image WD, kV, magnification, pixel size,
  tilt, rotation and stage position, same result screen and score (practice seeds).
- **Presets are one file**, `app/presets.json`. S2 values are the task's; S3 values are our proposal and editable.
- **One acquisition at a time on each microscope.** `SEM_PORTS` lists the twins the app may use (default `8400`).
  With `SEM_PORTS=8400,8500` two acquisitions run side by side, each on its own twin; a start when none is free
  gets 409 and the names of the runs that hold them. Every extra twin needs its own `sem-twin@N` service and
  memory: about 1.5 to 3 GB for the twin and as much again for the reconstruction, which runs inside the web
  app's memory limit (`APP_MEM`, 3G by default).
- **Cancel** stops the run at its next instrument call. A cancelled, failed or timed-out acquisition never reaches
  the analysis. `BENCH_RUN_TIMEOUT_S` (default 5400) stops a run that takes too long.
- **S2 aperture:** the run starts on 20 um, a move below 20 um is refused, and a run that ends below it fails.

## Speed and load

- **The job id is a hash of the input** (file bytes, kind, detector, parameters, pipeline version). Two tabs that send
  the same upload share one job. Re-running an example returns the finished result at once. No recompute.
- **Workers are processes**, one pool for the whole server (`JOB_WORKERS`, default CPU count minus 1). Heavy work never
  blocks the web server. A job waits as `queued` until a worker is free.
- **State is on disk** (`server/data/jobs/<id>/job.json`, written atomically). Several server processes can share it,
  and a restart loses nothing.
- **A reload always shows the latest data.** API answers are `no-store`. Files, previews and the page are `no-cache`
  with an `ETag`: the browser asks every time and gets `304 Not Modified` (no body) when nothing changed, so a reload
  costs one small request per file. Only the client build in `/assets/` (hashed file names) is cached for a year.
  Files also support byte ranges (`Range`). The policy is one middleware in `app/main.py`.
- **The 3D viewer gets a small model first.** `model_lod.ply` is made by vertex clustering (numpy, O(n)). The mock
  S3 model is 12.5 MB in full and 2.3 MB as the preview. Binary PLY, float32 positions.
- **Uploads stream to disk** with a size limit (`MAX_UPLOAD_MB`, default 500). They are hashed on the way and
  checked before a job is made. Unzipping refuses unsafe paths, password-protected zips and zip bombs.
- **The metadata file can have any name and sit in any folder.** `app/frameset.py` finds it by content and turns it
  into the `INTERFACES.md` format. Known layouts: the interface format (`meta.json`), the challenge export
  (`info.json`: no `kind`, no `frames[].file`, frames named `<index>_...png`), and the S3 capture package
  (`capture.json` with `views`, images in `views/<dir>/frames/` or `frames_A/`... for a segmented detector, whose
  segments are averaged per frame). `POST /api/inspect` (entry names and JSON texts, no images) gives the client the
  same answer before the upload. Every refusal is a sentence for the user: what is wrong, where, what to do.
- **Old jobs are deleted** after `JOB_TTL_HOURS` (default 24) when finished.

First timings on this machine, mock pipeline, 8 cores: S2 example 0.8 s, S3 example 1.1 s, API tests 4 s. These
measure the plumbing, not the real reconstruction, which does not exist yet.

## Settings (environment variables)

`SERVER_DATA_DIR`, `EXAMPLE_S2_DIR`, `MAX_UPLOAD_MB`, `JOB_WORKERS`, `JOB_EXECUTOR` (`process` or `thread`), `JOB_TTL_HOURS`,
`CORS_ORIGINS`.

## The real reconstruction

`app/pipeline.py` imports `reconstruction.s2` (Petar's method, see `reconstruction/s2.py`) and calls
`reconstruct(frames, meta, params)` with the uploaded frames. The S2 parameters of `GET /api/params/s2` are the keys of
`reconstruction.s2.PARAMS` (`window_px`, `smooth`, `lam`, `sigma_i`) with his tuned defaults; a test keeps the two equal.
Any frame count and uneven spacing work. `reconstruction.s3` does not exist yet, so S3 uploads are still a mock.

The S2 example runs the real code when `EXAMPLE_S2_DIR` names a frame folder (`meta.json` + `frames/`), else it is a
mock. The S3 example is always a mock. The detector choice `both` is stored in the job but nothing uses it yet.

Colours (one place, `app/maps.py`): the height preview is viridis over the 1st to 99th percentile, the range the legend
shows, shaded by slope. The working distance map has one turbo colour per recorded frame, red for the shortest distance
(highest) to blue for the longest. Bench runs get the same height preview from the server, old runs included.

Bump `PIPELINE_VERSION` in `app/config.py` whenever the output of a pipeline changes, or cached jobs come back.
