# 0002: Web app backend, first proposal

Date: 2026-12-15. Status: **proposed**. Needs a Slack `DECISION` post and reviewer-merger approval before the
contract in `INTERFACES.md` changes.

## What exists

`server/` is a runnable backend that follows the current API in `INTERFACES.md` and returns mock results. It adds a
few optional things on top (below). Nothing in `INTERFACES.md` is edited by this change.

## Proposed additions to the contract

| Addition | Why |
|---|---|
| `POST /api/jobs` accepts optional `params` (JSON string) | The sketches show a parameters box before reconstruction |
| `POST /api/jobs` accepts optional `detector`: `il`, `se`, `both` | The sketches show a detector selector |
| `GET /api/params/{kind}` | The client builds the parameters form from the server, so the two never drift apart |
| Job status adds `mock`, `params`, `detector`, `kind`, `job_id`, `timings` | The client must label mock results on screen |
| S3 result adds `model_lod.ply` | Fast first view in the 3D viewer, full model loads after |
| `reconstruct(frames, meta, params=None)` | Today the parameters cannot reach the algorithm |

## Open questions

1. What does `both` mean for a frame set: two frame sets (one per detector), or one set with two frames per
   working distance? `meta.json` has a single `detector` field today.
2. Is "SE" the SE2 detector of the twin?
3. Where does the app run: the university server, or one team laptop? This sets worker count and upload limits.
4. Which reconstruction parameters should the user see? The list in `server/app/params.py` is a guess.
