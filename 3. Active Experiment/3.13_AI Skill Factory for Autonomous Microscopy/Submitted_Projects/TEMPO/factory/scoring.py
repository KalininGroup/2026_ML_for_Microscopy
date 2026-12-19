"""Official score arithmetic, kept in one place.

official task score = success_rate / (1 + mean_runtime_seconds / 300)
overall score       = mean of the five task scores (a missing task scores 0)

*Official pass*  = the grader's ``ok`` flag. NOTE: the grader can give credit to a run that also
                   recorded an exception (seen in the Control V4 baseline height skill).
*Clean pass*     = ``ok`` AND no exception recorded.  The two are always reported separately.
"""
from __future__ import annotations

from .config import SCORE_TIME_CONSTANT_S

TASKS = ("tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count")


def official_pass(run: dict) -> bool:
    return run.get("ok") is True


def clean_pass(run: dict) -> bool:
    return run.get("ok") is True and not run.get("error")


def task_score(success_rate: float, mean_seconds: float) -> float:
    return success_rate / (1.0 + mean_seconds / SCORE_TIME_CONSTANT_S)


def summarize_runs(runs: list[dict]) -> dict:
    """Recompute success rate, clean rate, mean seconds and score from per-seed records."""
    n = len(runs)
    if n == 0:
        return dict(n=0, official_passes=0, clean_passes=0, exceptions=0, success_rate=None,
                    clean_rate=None, mean_seconds=None, score=None)
    passes = sum(official_pass(r) for r in runs)
    clean = sum(clean_pass(r) for r in runs)
    mean_s = sum(float(r["seconds"]) for r in runs) / n
    return dict(n=n, official_passes=passes, clean_passes=clean,
                exceptions=sum(1 for r in runs if r.get("error")),
                success_rate=passes / n, clean_rate=clean / n, mean_seconds=mean_s,
                score=task_score(passes / n, mean_s))


def overall_score(task_scores: dict, tasks=TASKS) -> float:
    return sum(float(task_scores.get(t) or 0.0) for t in tasks) / len(tasks)


def recompute_result(result: dict) -> dict:
    """Recompute every score in an official-format result dict and report agreement with embedded values."""
    out, ok = {}, True
    for t, body in result["tasks"].items():
        s = summarize_runs(body["runs"])
        agree = abs(s["score"] - body["score"]) < 1e-9
        ok &= agree
        out[t] = dict(s, embedded_score=body["score"], agrees=agree)
    overall = overall_score({t: v["score"] for t, v in out.items()}) if len(out) == len(TASKS) else None
    return dict(tasks=out, overall=overall, embedded_overall=result.get("score"), all_agree=ok)


def mean_of_group_scores(groups: dict) -> float:
    """Headline V4 number: mean of the official group scores (4 groups -> 0.979848)."""
    return sum(g["score"] for g in groups.values()) / len(groups)
