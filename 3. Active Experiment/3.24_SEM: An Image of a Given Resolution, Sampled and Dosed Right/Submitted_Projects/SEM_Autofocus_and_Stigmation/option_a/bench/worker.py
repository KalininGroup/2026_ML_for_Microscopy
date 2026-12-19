"""One evaluation worker: imports the solver from --repo, takes jobs (JSON lines) on stdin, answers one JSON line each.

Started by run.py as a subprocess per server, so the solver is imported in its own interpreter.
The solver's prints go to stderr; results go to the original stdout only.
"""
import argparse, hashlib, json, os, sys, time, traceback

RESET = ("AP_STIG_X", "AP_STIG_Y", "AP_APERTURE_ALIGN_X", "AP_APERTURE_ALIGN_Y", "AP_STIG_ALIGN_X", "AP_STIG_ALIGN_Y")


def _f(x):
    try:
        return float(x)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--no-reset", action="store_true")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--profile", default=None)
    a = ap.parse_args()

    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)                       # everything printed by the solver goes to stderr
    sys.stdout = sys.stderr

    repo = os.path.abspath(a.repo)
    root = os.path.dirname(repo) if not os.path.isdir(os.path.join(repo, "MLM3_Challenges")) else repo
    sys.path[:0] = [repo, os.path.join(root, "MLM3_Challenges")]
    from mlm3.sem import open_session
    from mlm3.sem.score import score_s1, S1_TASKS
    from sem_s1.solvers import rose_adaptive
    import mlm3.sem.score as score_mod
    score_hash = hashlib.sha1(open(score_mod.__file__, "rb").read()).hexdigest()[:10]
    for mod in (rose_adaptive,):
        if not os.path.abspath(mod.__file__).startswith(repo):
            raise SystemExit("imported %s from outside --repo" % mod.__file__)
    out.write(json.dumps({"ready": True, "score_py": score_hash}) + "\n")

    for line in sys.stdin:
        job = json.loads(line)
        seed, task = int(job["seed"]), job["task"]
        rec = dict(job, port=a.port, score_py=score_hash, error=None)
        try:
            s = open_session(task, seed, prefer="edmore", port=a.port)
            if s.backend != "edmore":
                raise RuntimeError("fell back to backend %r: no twin on port %d" % (s.backend, a.port))
            if not a.no_reset:                       # every run starts from a zeroed stigmator/alignments
                for n in RESET:
                    s.twin.Set(n, 0.0)
            t0 = time.time()
            try:
                kw = {"instrument": a.profile} if a.profile else {}
                info = rose_adaptive.solve(s.twin, task, **kw) or {}
            except Exception as ex:
                traceback.print_exc()
                rec["error"] = "%s: %s" % (type(ex).__name__, ex)
                info = {}
            rec["wall_solve_s"] = time.time() - t0
            r = score_s1(s, task)
            T = s.twin.TwinTruth()
            tgt = S1_TASKS[task]["target_nm"]
            res = _f(r.get("resolution_nm"))
            rec.update(passed=bool(r.get("passed")), score=_f(r.get("score")), time_s=_f(r.get("time_s")),
                       resolution_nm=res, pixel_nm=_f(r.get("pixel_nm")), cnr=_f(r.get("cnr")),
                       checks={k: bool(v) for k, v in (r.get("checks") or {}).items()}, target_nm=tgt,
                       res_over_target=res / tgt if res is not None else None,
                       truth_d50_nm=_f(T.get("probe_d50_m")) * 1e9 if T.get("probe_d50_m") is not None else None,
                       truth_defocus_nm=_f(T.get("defocus_m")) * 1e9 if T.get("defocus_m") is not None else None,
                       truth_residual_stig=T.get("residual_stig"), truth_residual_aperture=T.get("residual_aperture"),
                       truth_residual_stig_centring=T.get("residual_stig_centring"),
                       truth_hidden_aperture=T.get("hidden_aperture"), truth_hidden_stig_centring=T.get("hidden_stig_centring"),
                       info={k: v for k, v in info.items() if isinstance(v, (int, float, str, bool, type(None)))})
        except Exception as ex:
            traceback.print_exc()
            rec.setdefault("passed", False)
            rec["error"] = (rec["error"] + " | " if rec["error"] else "") + "harness %s: %s" % (type(ex).__name__, ex)
        out.write(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")


if __name__ == "__main__":
    main()
