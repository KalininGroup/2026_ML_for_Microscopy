"""METRIX Workbench local server (FastAPI + uvicorn, offline, no API keys).

Launch from the repository clone:

    C:\\Python314\\python.exe workbench\\serve.py --port 8765

Then open http://127.0.0.1:8765/ .
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

WORKBENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = WORKBENCH_DIR.parent
for _p in (str(REPO_ROOT), str(WORKBENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import FastAPI, HTTPException, Query, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from workbench.benchmark import EXPECTED_FILES, benchmark_public  # noqa: E402
from workbench.engine_adapter import (  # noqa: E402
    POLICY_VIEWS,
    WORKBENCH_VERSION,
    DataUnavailable,
    EnginePaths,
    ObservationEngine,
    PolicyViolation,
    UnknownROI,
    resolve_paths,
)
from workbench.evaluation import EvaluationService  # noqa: E402
from workbench.export import build_roi_export  # noqa: E402
from workbench.u1_supplement import U1Supplement, U1Unavailable  # noqa: E402

STATIC_DIR = WORKBENCH_DIR / "static"
PNG_HEADERS = {"Cache-Control": "no-store"}


class StartRequest(BaseModel):
    roi: str
    sid: str | None = None


class RequestViewBody(BaseModel):
    view: str


def _eval_enabled_from_env() -> bool:
    return os.environ.get("METRIX_EVAL_DISABLED", "").strip().lower() not in ("1", "true", "yes", "on")


def create_app(
    paths: EnginePaths | None = None,
    *,
    engine: ObservationEngine | None = None,
    dataset: Any | None = None,
    eval_enabled: bool | None = None,
    use_cache: bool = True,
    force_refit: bool = False,
    warmup: bool = True,
    u1_dir: str | os.PathLike | None = None,
) -> FastAPI:
    """Build the FastAPI application.  ``engine``/``dataset``/``eval_enabled`` are injectable for tests."""
    paths = paths or resolve_paths()
    app = FastAPI(
        title="METRIX Workbench",
        version=WORKBENCH_VERSION,
        description="Local interactive workbench over the frozen METRIX v1 SEM metrology engine (observation-state replay + evaluation-only retrospective mode).",
        docs_url="/api/docs",
        redoc_url=None,
    )
    state = SimpleNamespace()
    app.state = state
    state.paths = paths
    startup_error: str | None = None
    if engine is None:
        try:
            engine = ObservationEngine(paths, dataset=dataset, use_cache=use_cache, verify=warmup)
            if warmup and force_refit:
                engine.warmup(force_refit=True)
        except DataUnavailable as exc:
            engine = None
            startup_error = str(exc)
        except Exception as exc:  # pragma: no cover - defensive
            engine = None
            startup_error = f"{type(exc).__name__}: {exc}"
    state.engine = engine
    state.engine_error = startup_error or (getattr(engine, "load_error", None) if engine is not None else None)
    if state.engine is not None and engine is not None and engine.load_error:
        state.engine_error = engine.load_error
    if eval_enabled is None:
        eval_enabled = _eval_enabled_from_env()
    # SUPPLEMENTARY METRIX-U1 report (read-only precomputed files; independent of the v1 engine).
    # Its evaluation-only fields follow the same opt-in switch as the v1 evaluation layer.
    state.u1 = U1Supplement(u1_dir)
    state.u1_eval_allowed = bool(eval_enabled)
    state.eval_enabled = bool(eval_enabled) and state.engine is not None and state.engine_error is None
    state.evaluation = None
    if state.eval_enabled:
        try:
            state.evaluation = EvaluationService(state.engine)
        except Exception as exc:  # pragma: no cover - defensive
            state.eval_enabled = False
            state.evaluation = None
            state.eval_error = f"{type(exc).__name__}: {exc}"
    state.eval_error = getattr(state, "eval_error", None)
    state.benchmark = None
    state.benchmark_loaded_at = None
    state.cache = SimpleNamespace(use_cache=use_cache, force_refit=force_refit, warmup=warmup)

    # ------------------------------------------------------------------ helpers

    def need_engine() -> ObservationEngine:
        if state.engine is None or state.engine_error:
            raise HTTPException(
                status_code=503,
                detail=state.engine_error or "METRIX engine is not available.",
            )
        return state.engine

    def get_session(sid: str):
        eng = need_engine()
        try:
            return eng, eng.get_session(sid)
        except KeyError:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown replay session '{sid}'. Start a new replay session for the ROI (state is server-side and never reused).",
            )

    def need_eval() -> EvaluationService:
        if not state.eval_enabled or state.evaluation is None:
            raise HTTPException(
                status_code=403,
                detail="Evaluation layer is disabled (METRIX_EVAL_DISABLED). Replay decisions are unaffected and no reference data is loaded.",
            )
        return state.evaluation

    def get_benchmark() -> dict[str, Any]:
        if state.benchmark is None:
            state.benchmark = benchmark_public(paths.results_dir)
            state.benchmark_loaded_at = time.time()
        return state.benchmark

    def acquired_session(sid: str, view: str):
        eng, session = get_session(sid)
        if view == "se_high":
            raise HTTPException(
                status_code=403,
                detail="se_high is not part of frozen METRIX v1 (unavailable / not implemented). No se_high image, mask or overlay is exposed.",
            )
        if view not in POLICY_VIEWS:
            raise HTTPException(status_code=404, detail=f"Unknown view '{view}'.")
        if view not in session.acquired:
            raise HTTPException(
                status_code=403,
                detail=(
                    f"View '{view}' has not been acquired in replay session '{sid}' "
                    f"(acquired: {', '.join(session.acquired) if session.acquired else 'none'}; state: {session.state}). "
                    "Replay mode exposes acquired observations only."
                ),
            )
        return eng, session

    # ------------------------------------------------------------------ static UI

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=500, detail="Workbench UI assets are missing (workbench/static/index.html).")
        return FileResponse(str(index_path), media_type="text/html", headers={"Cache-Control": "no-store"})

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    # ------------------------------------------------------------------ meta

    @app.get("/api/health")
    def health():
        eng = state.engine
        return {
            "status": "ok" if (eng is not None and not state.engine_error) else "degraded",
            "workbench_version": WORKBENCH_VERSION,
            "engine_ready": bool(eng is not None and not state.engine_error),
            "engine_error": state.engine_error,
            "evaluation_enabled": bool(state.eval_enabled),
            "data_dir": str(paths.data_dir),
            "results_dir": str(paths.results_dir),
            "benchmark_available": bool(get_benchmark().get("available")) if paths.results_dir.exists() else False,
        }

    @app.get("/api/meta")
    def meta():
        eng = need_engine()
        payload = eng.meta_public()
        payload["evaluation_enabled"] = bool(state.eval_enabled)
        payload["evaluation_note"] = (
            "Evaluation layer available (retrospective, explicit opt-in only)."
            if state.eval_enabled
            else "Evaluation layer disabled; replay decisions are unaffected."
        )
        payload["benchmark_available"] = bool(get_benchmark().get("available"))
        return payload

    @app.get("/api/rois")
    def rois():
        return {"rois": need_engine().rois_public()}

    @app.get("/api/rois/{roi}")
    def roi_detail(roi: str):
        try:
            return need_engine().roi_meta(roi)
        except UnknownROI:
            raise HTTPException(status_code=404, detail=f"Unknown ROI: {roi}")

    # ------------------------------------------------------------------ observation-state replay

    @app.post("/api/replay/start")
    def replay_start(body: StartRequest):
        eng = need_engine()
        try:
            session = eng.start(body.roi, sid=body.sid)
        except UnknownROI:
            raise HTTPException(status_code=404, detail=f"Unknown ROI: {body.roi}")
        return eng.public_state(session)

    @app.post("/api/replay/full")
    def replay_full(body: StartRequest):
        """Convenience: fresh session for the ROI, replayed deterministically to a final decision."""
        eng = need_engine()
        try:
            session = eng.start(body.roi, sid=body.sid)
            eng.auto(session)
        except UnknownROI:
            raise HTTPException(status_code=404, detail=f"Unknown ROI: {body.roi}")
        return eng.public_state(session)

    @app.get("/api/replay/{sid}")
    def replay_state(sid: str):
        eng, session = get_session(sid)
        return eng.public_state(session)

    @app.post("/api/replay/{sid}/step")
    def replay_step(sid: str):
        eng, session = get_session(sid)
        eng.step(session)
        return eng.public_state(session)

    @app.post("/api/replay/{sid}/auto")
    def replay_auto(sid: str):
        eng, session = get_session(sid)
        eng.auto(session)
        return eng.public_state(session)

    @app.post("/api/replay/{sid}/reset")
    def replay_reset(sid: str):
        eng, session = get_session(sid)
        fresh = eng.reset(sid)
        return eng.public_state(fresh)

    @app.post("/api/replay/{sid}/request")
    def replay_request(sid: str, body: RequestViewBody):
        eng, session = get_session(sid)
        try:
            eng.request_view(sid, body.view)
        except PolicyViolation as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except UnknownROI:
            raise HTTPException(status_code=404, detail="Unknown ROI")
        return eng.public_state(eng.get_session(sid))

    # --- acquired-only PNG assets (observation viewer) ---

    @app.get("/api/replay/{sid}/image/{view}.png")
    def replay_image(sid: str, view: str):
        eng, _ = acquired_session(sid, view)
        session = eng.get_session(sid)
        return Response(content=eng.image_png(session.roi, view), media_type="image/png", headers=PNG_HEADERS)

    @app.get("/api/replay/{sid}/mask/{view}.png")
    def replay_mask(sid: str, view: str):
        eng, session = acquired_session(sid, view)
        return Response(content=eng.mask_png(session.roi, view), media_type="image/png", headers=PNG_HEADERS)

    @app.get("/api/replay/{sid}/overlay/{view}.png")
    def replay_overlay(sid: str, view: str):
        eng, session = acquired_session(sid, view)
        return Response(content=eng.overlay_rgba_png(session.roi, view), media_type="image/png", headers=PNG_HEADERS)

    # ------------------------------------------------------------------ evaluation-only (retrospective)

    def _consistency(session, payload: dict[str, Any]) -> dict[str, Any]:
        dec = session.final_decision or {}
        act = payload["actual"]
        checks = {
            "accepted_equal": bool(dec.get("accepted")) == bool(act["accepted"]),
            "reason_equal": dec.get("reason") == act["reason"],
            "requested_equal": str(dec.get("requested", "")).split(";") == act["requested"],
            "prediction_equal": abs(float(dec.get("prediction_fraction", float("nan"))) - float(act["prediction_fraction"])) <= 1e-12,
            "cost_equal": abs(float(dec.get("cost_proxy", float("nan"))) - float(act["cost_proxy"])) <= 1e-6,
        }
        return {
            "session_id": session.sid,
            "session_action": session.decision_kind,
            "engine_recomputed_action": "ACCEPT" if act["accepted"] else "ABSTAIN",
            "engine_recomputed_reason": act["reason"],
            "consistent_with_session_decision": all(checks.values()),
            "checks": checks,
        }

    @app.get("/api/evaluation/session/{sid}")
    def evaluation_session(sid: str):
        ev = need_eval()
        eng, session = get_session(sid)
        if session.state != "decided":
            raise HTTPException(
                status_code=409,
                detail=(
                    "Evaluation mode is retrospective and only available AFTER the replay decision is final. "
                    f"Session state: {session.state}. Finish the replay first; reference data is never used before a decision."
                ),
            )
        payload = copy.deepcopy(ev.evaluate(session.roi))
        payload["assets"] = {
            "reference_mask_png": f"/api/evaluation/session/{sid}/reference-mask.png",
            "reference_overlay_png": f"/api/evaluation/session/{sid}/reference-overlay.png",
        }
        payload["session_check"] = _consistency(session, payload)
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.get("/api/evaluation/session/{sid}/reference-mask.png")
    def evaluation_reference_mask(sid: str):
        ev = need_eval()
        _, session = get_session(sid)
        if session.state != "decided":
            raise HTTPException(status_code=409, detail="Evaluation-only reference mask is available only after the decision is final.")
        return Response(content=ev.reference_mask_png(session.roi), media_type="image/png", headers=PNG_HEADERS)

    @app.get("/api/evaluation/session/{sid}/reference-overlay.png")
    def evaluation_reference_overlay(sid: str):
        ev = need_eval()
        _, session = get_session(sid)
        if session.state != "decided":
            raise HTTPException(status_code=409, detail="Evaluation-only reference overlay is available only after the decision is final.")
        return Response(content=ev.reference_overlay_png(session.roi, "bse_low"), media_type="image/png", headers=PNG_HEADERS)

    # ------------------------------------------------------------------ benchmark (read-only frozen artefacts)

    @app.get("/api/benchmark")
    def benchmark():
        return get_benchmark()

    @app.get("/api/benchmark/source/{name}")
    def benchmark_source(name: str):
        if name not in EXPECTED_FILES:
            raise HTTPException(status_code=404, detail=f"'{name}' is not a frozen v1_outer source artefact.")
        path = paths.results_dir / "v1_outer" / name
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Frozen artefact not found: {path}")
        media = "image/png" if name.endswith(".png") else ("application/json" if name.endswith(".json") else "text/csv")
        return FileResponse(str(path), media_type=media, filename=name)

    # ------------------------------------------------------------------ SUPPLEMENTARY: METRIX-U1 (read-only, retrospective)

    def u1_call(fn, *args):
        try:
            return fn(*args)
        except U1Unavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    def u1_eval_flag(include_evaluation: int) -> bool:
        if include_evaluation and not state.u1_eval_allowed:
            raise HTTPException(
                status_code=403,
                detail="Evaluation layer is disabled (METRIX_EVAL_DISABLED); U1 reference/error fields are not served.",
            )
        return bool(include_evaluation)

    @app.get("/api/u1/meta")
    def u1_meta(include_evaluation: int = Query(0, ge=0, le=1)):
        payload = u1_call(state.u1.meta_payload, u1_eval_flag(include_evaluation))
        payload["evaluation_layer_enabled"] = bool(state.u1_eval_allowed)
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.get("/api/u1/rois")
    def u1_rois(tau: float | None = Query(None), include_evaluation: int = Query(0, ge=0, le=1)):
        inc = u1_eval_flag(include_evaluation)
        try:
            payload = u1_call(state.u1.rows_payload, tau, inc)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.get("/api/u1/roi/{roi}")
    def u1_roi(roi: str, tau: float | None = Query(5.0), include_evaluation: int = Query(0, ge=0, le=1)):
        inc = u1_eval_flag(include_evaluation)
        try:
            payload = u1_call(state.u1.roi_payload, roi, tau, inc)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Unknown ROI in METRIX-U1 traces: {roi}")
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------------ export (actual selected state)

    @app.get("/api/export/{sid}")
    def export_state(sid: str, format: str = Query("zip", pattern="^(zip|json)$"), include_evaluation: int = Query(0, ge=0, le=1)):
        eng, session = get_session(sid)
        include_eval = bool(include_evaluation)
        try:
            bundle = build_roi_export(
                eng,
                state.evaluation if state.eval_enabled else None,
                session,
                include_evaluation=include_eval,
                eval_enabled=bool(state.eval_enabled),
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        if format == "json":
            return JSONResponse(bundle["json"], headers={"Cache-Control": "no-store", "Content-Disposition": f'inline; filename="{bundle["filename_stem"]}.json"'})
        return Response(
            content=bundle["zip_bytes"],
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{bundle["filename_stem"]}.zip"', "Cache-Control": "no-store"},
        )

    # ------------------------------------------------------------------ error handlers

    @app.exception_handler(UnknownROI)
    def unknown_roi_handler(request: Request, exc: UnknownROI):
        return JSONResponse(status_code=404, content={"detail": f"Unknown ROI: {exc.args[0] if exc.args else ''}"})

    @app.exception_handler(PolicyViolation)
    def policy_violation_handler(request: Request, exc: PolicyViolation):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    return app


# For `uvicorn --factory workbench.serve:create_app` (uses env configuration / default cache).
# `serve.py` itself calls create_app() once after parsing arguments.

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="METRIX Workbench local server (offline; no API keys).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", default=None, help="Processed data dir (default: env METRIX_DATA_DIR or G:\\michack3-work\\data\\processed)")
    parser.add_argument("--results-dir", default=None, help="Frozen results dir (default: env METRIX_RESULTS_DIR or <clone>/results)")
    parser.add_argument("--no-cache", action="store_true", help="Do not read/write workbench/.cache fold-model cache")
    parser.add_argument("--refit", action="store_true", help="Ignore cache and refit all three fold models with fit_final_v1")
    parser.add_argument("--no-prewarm", action="store_true", help="Do not prewarm the engine before serving (lazy warmup on first API call)")
    args = parser.parse_args(argv)

    import uvicorn

    paths = resolve_paths(args.data_dir, args.results_dir)
    print(f"[METRIX Workbench] data dir   : {paths.data_dir}")
    print(f"[METRIX Workbench] results dir: {paths.results_dir}")
    t0 = time.time()
    app_obj = create_app(
        paths,
        use_cache=not args.no_cache,
        force_refit=args.refit,
        warmup=not args.no_prewarm,
    )
    st = app_obj.state
    if st.engine is None or st.engine_error:
        print(f"[METRIX Workbench] WARNING engine not ready: {st.engine_error}")
    else:
        eng = st.engine
        print(
            "[METRIX Workbench] engine ready in %.1fs (cache hit=%s, frozen rows matched %s/%s, mismatches=%s)"
            % (
                time.time() - t0,
                eng.cache_status.get("loaded"),
                eng.verification.get("matched"),
                eng.verification.get("checked"),
                len(eng.verification.get("mismatches", [])),
            )
        )
    print(f"[METRIX Workbench] evaluation layer enabled: {st.eval_enabled}")
    print(f"[METRIX Workbench] open http://{args.host}:{args.port}/")
    uvicorn.run(app_obj, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
