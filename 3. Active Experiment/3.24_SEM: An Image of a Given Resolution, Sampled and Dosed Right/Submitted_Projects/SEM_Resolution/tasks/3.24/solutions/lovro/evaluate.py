import sys, json, time, numpy as np
from envsem import *
from mlm3.sem import open_session
from mlm3.sem.score import score_s1, S1_TASKS
from s1_tool import S1Tool
STORE = {0: "1024 * 768", 2: "2048 * 1536"}
def run_one(task, seed, verbose=False):
    s = open_session(task, seed, prefer="harness")
    T = S1_TASKS[task]
    if abs(s.twin.Get("AP_ACTUALKV", 0)[1] / 1e3 - T["eht_kv"]) > 1e-3:
        from mlm3.sem import set_kv; set_kv(s.twin, T["eht_kv"])
    tool = S1Tool(s.twin, T["target_nm"], STORE[T["store"]], log=(print if verbose else (lambda *a: None)))
    tool.run()
    r = score_s1(s); r["frames"] = tool.frames
    return r
if __name__ == "__main__":
    tasks = sys.argv[1].split(",") if len(sys.argv) > 1 else ["S1-a", "S1-b", "S1-c"]
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 3, 4, 5]
    out = []
    for t in tasks:
        for sd in seeds:
            t0 = time.time(); r = run_one(t, sd)
            out.append(r); print(t, sd, "pass" if r["passed"] else "FAIL", {k: v for k, v in r["checks"].items() if not v}, "d50 %.2f px %.2f cnr %.1f t %.2f s frames %d score %.3f (wall %.0fs)" % (r["resolution_nm"], r["pixel_nm"], r["cnr"], r["time_s"], r["frames"], r["score"], time.time() - t0), flush=True)
    print("MEAN SCORE", np.mean([r["score"] for r in out]), "pass rate", np.mean([r["passed"] for r in out]))
    json.dump(out, open("eval_%s.json" % "_".join(tasks), "w"), indent=1, default=str)
