"""Execution-guided, DETERMINISTIC repair of the C2 walk target for a benchmark profile (no LLM involved).

    incumbent skill --live twin--> official result --> structured diagnosis (BIASED_FIXED_POINT?)
        --> factory-side calibration on the same twin (truth allowed during development: c2Aperture)
        --> measured walk of a centred aperture b0 --> candidate = incumbent with target constant := round(b0, 10 nm)
        --live twin--> official result --> deterministic promotion (promotion.promote) --> optional cross-profile check

Every number in the written record comes from a run made by this command; nothing is copied from elsewhere.
usage: python -m factory c2-compat --live [--profile public] [--first-seed 1 --seeds 3] [--cross-profile]
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import config, diagnosis
from .config import Budget, ROOT, dump_json
from .promotion import promote
from .scoring import summarize_runs
from .simulator import EdmoreBackend, folder_hashes

TARGET_INLINE = re.compile(r"np\.array\(\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]\)-beta")
TARGET_CONST = re.compile(r"WALK_TARGET_NM=np\.array\(\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]\)")
CONST_COMMENT = ("# Intensity-walk target (nm per unit intensity, image frame). With the beam on the C2 lens axis a centred C2\n"
                 "# aperture leaves the beam stationary when the intensity changes (null walk), the standard condenser-aperture criterion.\n")


def _fmt(v: float) -> str:
    return f"{v:.0f}."


def retarget(src: str, target: tuple[float, float]) -> str:
    """Deterministically set the walk target of a V4/V5-family C2 skill. Raises if no target is found."""
    lit = f"WALK_TARGET_NM=np.array([{_fmt(target[0])},{_fmt(target[1])}])"
    if TARGET_CONST.search(src):
        return TARGET_CONST.sub(lit, src, count=1)
    if not TARGET_INLINE.search(src):
        raise ValueError("no walk-target literal found in the C2 skill")
    src = TARGET_INLINE.sub("WALK_TARGET_NM-beta", src, count=1)
    src = src.replace("description='Calibrate aperture response around crossover and cancel excess beam walk'",
                      "description='Centre the C2 aperture on the intensity-walk null (beam stationary through crossover)'" if target == (0.0, 0.0)
                      else "description='Centre the C2 aperture on the calibrated intensity-walk target'")
    anchor = "MODE='median'\n"
    if anchor not in src:
        raise ValueError("unexpected C2 skill layout")
    return src.replace(anchor, anchor + CONST_COMMENT + lit + "\n", 1)


def current_target(src: str):
    m = TARGET_CONST.search(src) or TARGET_INLINE.search(src)
    return (float(m.group(1)), float(m.group(2))) if m else None


def _eval(be, folder, seeds):
    res = be.run(folder, ["center_c2_aperture"], seeds)
    body = res["tasks"]["center_c2_aperture"]
    return res, body, summarize_runs(body["runs"])


def run(profile: str | None = None, seeds=(1, 2, 3), calib_seeds=(1, 2, 3), incumbent: Path | None = None, cross_profile: bool = False,
        out: Path | None = None, log=print) -> dict:
    profile = config.active_profile(profile)
    seeds = config.check_seeds(seeds, "dev")
    config.check_seeds(calib_seeds, "dev")
    out = Path(out or ROOT / "runs" / f"c2compat-{profile}-{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    inc_file = Path(incumbent or ROOT / "releases" / "V5" / "skills" / "center_c2_aperture.py")
    be = EdmoreBackend(profile=profile)
    rec = dict(kind="c2_compat_repair", evidence_kind="live", llm_calls=0, profile=profile, seeds=list(seeds), calibration_seeds=list(calib_seeds),
               incumbent=str(inc_file.relative_to(ROOT)) if inc_file.is_relative_to(ROOT) else str(inc_file), started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    t0 = time.time()
    (out / "incumbent").mkdir(exist_ok=True)
    (out / "incumbent" / "center_c2_aperture.py").write_text(inc_file.read_text())
    log(f"[c2-compat] 1/5 evaluate incumbent on profile {profile} (live twin) ...")
    res_i, body_i, s_i = _eval(be, out / "incumbent", seeds)
    dump_json(res_i, out / "incumbent_result.json")
    diag = diagnosis.diagnose_task_result("center_c2_aperture", body_i)
    dump_json(diag, out / "incumbent_diagnosis.json")
    rec.update(upstream_commits=res_i.get("upstream_commits"), incumbent_sha256=folder_hashes(out / "incumbent")["center_c2_aperture"],
               incumbent_target_nm=current_target(inc_file.read_text()), incumbent_summary=s_i, incumbent_codes=diag["code_counts"],
               incumbent_sim_s=sum(r["seconds"] for r in body_i["runs"]))
    log(f"        incumbent: {s_i['official_passes']}/{s_i['n']} official, score {s_i['score']:.4f}, codes {diag['code_counts']}")
    if s_i["clean_rate"] == 1.0:
        rec.update(decision="nothing_to_repair", wall_s=round(time.time() - t0, 1))
        dump_json(rec, out / "record.json")
        log("[c2-compat] incumbent passes on this profile: nothing to repair")
        return rec
    log("[c2-compat] 2/5 factory-side calibration of the walk target (uses twin truth; development only) ...")
    raw = be.run_script(ROOT / "compat" / "c2_walk_calibration.py", [",".join(map(str, calib_seeds)), str(inc_file)])
    cal = json.loads(raw)
    dump_json(cal, out / "calibration.json")
    b0 = [round(v / 10.0) * 10.0 + 0.0 for v in cal["walk_target_median"]]
    rec.update(calibration=dict(walk_target_median=cal["walk_target_median"], gain_median=cal["gain_median"], rounded_target_nm=b0))
    log(f"        measured walk of a centred aperture: {[round(v, 1) for v in cal['walk_target_median']]} nm/unit -> target {b0}")
    log("[c2-compat] 3/5 deterministic candidate: incumbent with the measured target ...")
    cand_src = retarget(inc_file.read_text(), (b0[0], b0[1]))
    (out / "candidate").mkdir(exist_ok=True)
    (out / "candidate" / "center_c2_aperture.py").write_text(cand_src)
    rec["candidate_sha256"] = folder_hashes(out / "candidate")["center_c2_aperture"]
    log("[c2-compat] 4/5 evaluate candidate on the same profile (live twin) ...")
    res_c, body_c, s_c = _eval(be, out / "candidate", seeds)
    dump_json(res_c, out / "candidate_result.json")
    promoted, why = promote(dict(clean_rate=s_i["clean_rate"], score=s_i["score"]), s_c, Budget())
    rec.update(candidate_summary=s_c, candidate_sim_s=sum(r["seconds"] for r in body_c["runs"]), decision="promoted" if promoted else "rejected", decision_reason=why)
    log(f"        candidate: {s_c['official_passes']}/{s_c['n']} official, score {s_c['score']:.4f} -> {rec['decision']} ({why})")
    if cross_profile:
        other = config.HISTORICAL_PROFILE if profile != config.HISTORICAL_PROFILE else config.DEFAULT_PROFILE
        log(f"[c2-compat] 5/5 cross-profile check of the candidate on {other} (expected to show profile specificity) ...")
        try:
            res_x, body_x, s_x = _eval(EdmoreBackend(profile=other), out / "candidate", seeds)
            dump_json(res_x, out / f"candidate_result_{other}.json")
            rec["cross_profile"] = dict(profile=other, summary=s_x, upstream_commits=res_x.get("upstream_commits"))
            log(f"        on {other}: {s_x['official_passes']}/{s_x['n']} official")
        except Exception as e:   # the other profile may not be set up
            rec["cross_profile"] = dict(profile=other, error=str(e)[:300])
    rec["wall_s"] = round(time.time() - t0, 1)
    dump_json(rec, out / "record.json")
    log(f"[c2-compat] record: {out / 'record.json'}")
    return rec
