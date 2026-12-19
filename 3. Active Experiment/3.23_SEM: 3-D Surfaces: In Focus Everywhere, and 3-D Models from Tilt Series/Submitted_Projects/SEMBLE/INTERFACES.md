# Interfaces

The contracts between modules.

**Rule:** changing anything here needs (1) a Slack `DECISION` post, (2) reviewer-merger approval, (3) a note in `docs/decisions/`. Never change an interface silently inside your own module.

## Frame set (acquisition to reconstruction to web app)

A frame set is a folder:

```
<set_name>/
  meta.json
  frames/000.png, 001.png, ...
  truth/            (optional, practice seeds only)
```

Frames are 8-bit grayscale PNG, as grabbed from the microscope, full size (2048 x 1536).

`meta.json`:

```json
{
  "kind": "focus_stack",
  "task": "S2-a",
  "seed": 3,
  "kv": 15.0,
  "mag": 40000,
  "pixel_nm": 12.2,
  "detector": "InLens",
  "aperture_um": 20,
  "image_size": [2048, 1536],
  "instrument_time_s": 0.0,
  "frames": [
    {"file": "frames/000.png", "wd_mm": 5.0, "tilt_deg": 0.0, "rot_deg": 0.0, "stage_mm": [0.0, 0.0, 0.0]}
  ]
}
```

`kind` is `focus_stack` or `tilt_series`. Frames are listed in the same order as the files. `instrument_time_s` is the session clock for the whole set (it costs score).

## Reconstruction functions (reconstruction to others)

```python
# reconstruction/s2.py
def reconstruct(frames: list, meta: dict) -> dict:
    """frames: list of uint8 arrays (H x W). Returns
    {"image": uint8 (H x W), "focus_wd_mm": float32 (H x W), "height_um": float32 (H x W)}"""

# reconstruction/s3.py
def reconstruct(frames: list, meta: dict, out_path: str) -> None:
    """Writes a PLY mesh in µm. x, y along the stage axes at zero tilt and rotation, relative to
    the centre of the region of interest, z up."""
```

## Acquisition functions (acquisition to others)

```python
# acquisition/stacks.py
def focus_stack(s, wd_list_mm) -> tuple   # (frames, meta)
def tilt_series(s, views) -> tuple        # views = [(tilt_deg, rot_deg), ...]; returns (frames, meta)
def save_set(frames, meta, folder) -> None
def load_set(folder) -> tuple             # (frames, meta)
```

Scored entry points: `acquisition/run_s2.py` and `acquisition/run_s3.py` each define `run(s)`. They acquire, call the reconstruction function, and return what the score functions need.

## API (web app server to client)

| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/api/health` | none | `{"status": "ok"}` |
| GET | `/api/examples` | none | `{"examples": [{"name": "str", "kind": "s2"}]}` |
| POST | `/api/examples/{name}/run` | none | `{"job_id": "str"}` |
| POST | `/api/jobs` | multipart: `kind` ("s2" or "s3"), `file` (zip of a frame set) | `{"job_id": "str"}` |
| GET | `/api/jobs/{job_id}` | none | `{"status": "queued", "error": null, "files": []}` |
| GET | `/api/jobs/{job_id}/files/{name}` | none | the file |

`status` is `queued`, `running`, `done` or `failed`.

Result files for S2: `all_in_focus.png`, `height_preview.png` (coloured), `height_um.npy`, `focus_wd_mm.npy`. For S3: `model.ply`.

Errors: HTTP 400, 404 or 500 with `{"error": "what went wrong"}`.

## Files

- Data sets and model weights: shared Drive, not in git. Reference them by name.
- Code and JSON keys: `snake_case`. Timestamps: ISO 8601, UTC.

## Changelog

| Date | Change | Decided by | Link |
|---|---|---|---|
| 2026-12-15 | First contracts for challenge 3.23 | Nemanja | docs/decisions/0001-challenge-3-23.md |
