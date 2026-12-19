# agent layer over the Lupini fine stage: Claude makes the per-round call that exp27's rules make (apply,
# discard, stop), from the same evidence: ring contrast q of the pair, size of the proposed correction, and
# the history of both. the fast loop (images, ring fits, coarse stage) stays plain code, as in RL_STEM; only
# the decision between fits goes to the model, about 6-12 calls per episode. Claude never sees the true E.
# scored against exp27 on the same draws, films and noise seeds.
# usage: python align/exp28_agent.py <src A> <dC1 A> <first draw> <last draw> [effort]
import sys, json; sys.path.insert(0, "align"); sys.path.insert(0, ".")
import numpy as np, ronchsim as R, measure as M, lupini as L
import exp27_guard as G
from mickit.agent import run_agent

# v1 (Dec 15 pilot, $0.81): 0 of 8 aligned at 0.5 A where the plain loop aligns 7 of 8. its prompt anchored
# "clean q is about 0.13" and "big steps are dangerous", so it discarded first proposals of 31-37 units with
# q 0.06-0.11 that were real. v2 states the ranges actually measured (exp26/27/29) and adds undo, so the agent
# can test a step by its effect instead of refusing it
SYSTEM = """You run the fine stage of an aberration-corrector alignment on a STEM. A coarse stage has already run.
Each fine round takes a Ronchigram pair at +-D defocus, fits Thon rings in local segments, and proposes a correction.
Evidence per round: q, the mean ring match over segments, and size, the largest proposed correction in units of
pi/4 phase at 30 mrad. Measured on this instrument:
- q below about 0.05 means no rings: the proposal is noise. Do not apply it.
- Right after the coarse stage, q of 0.06-0.11 with sizes of 20-40 is normal and real; applying it usually brings
  the next round's size down several-fold. Low q here means the column is far out, not that the fit is wrong.
- The test of a proposal is what it does: apply it, and if the next round's size grows by more than 2x (or q drops
  toward 0.05), call undo_last and stop. A proposal that repeats with similar size while nothing was applied is real.
- Converging loops shrink to sizes of 1-2; stop there.
You have at most 6 rounds; defocus cycles 300, 350, 400 nm. Say in one sentence why, each time."""


def episode(k, src, dC1, effort):
    img, hid, knob = G.setup(k, src, dC1)
    E0 = R.phase_error(M.to_ab(hid + knob))
    st = dict(knob=knob, r=0, pending=None, log=[], done=None)

    def fine_round():
        if st["done"] or st["r"] >= 6:
            return "No rounds left. Call stop.", []
        d = (300, 350, 400)[st["r"] % 3]
        c, q = G.fit_q({d * 10: img(st["knob"], d), -d * 10: img(st["knob"], -d)}, half=48, step=16)
        st["r"] += 1; st["pending"] = c
        size = float(np.max(np.abs(c / L.TU)))
        st["log"].append(dict(round=st["r"], d=d, q=round(q, 3), size=round(size, 2), action=None))
        return json.dumps(dict(round=st["r"], defocus_nm=d, q=round(q, 3), size=round(size, 2), history=st["log"][:-1])), []

    def decide(action):
        if st["pending"] is None:
            return "No pending correction; run fine_round first.", []
        if action == "apply":
            st["knob"] = st["knob"] - st["pending"]; st["last"] = st["pending"]
        st["log"][-1]["action"] = action; st["pending"] = None
        return f"{action}ed.", []

    def undo_last():
        if st.get("last") is None:
            return "Nothing to undo.", []
        st["knob"] = st["knob"] + st["last"]; st["last"] = None
        st["log"].append(dict(action="undo_last"))
        return "Last applied correction reverted.", []

    def stop(reason):
        st["done"] = reason
        return "Stopped.", []

    tools = [
        dict(name="fine_round", description="Acquire a +-D Ronchigram pair at the next defocus and fit it. Returns q, size and the round history. The correction is held until you apply or discard it.",
             input_schema={"type": "object", "properties": {}, "additionalProperties": False}, fn=lambda: fine_round()),
        dict(name="apply_correction", description="Apply the pending correction to the corrector.",
             input_schema={"type": "object", "properties": {}, "additionalProperties": False}, fn=lambda: decide("apply")),
        dict(name="discard_correction", description="Drop the pending correction without applying it.",
             input_schema={"type": "object", "properties": {}, "additionalProperties": False}, fn=lambda: decide("discard")),
        dict(name="undo_last", description="Revert the most recently applied correction.",
             input_schema={"type": "object", "properties": {}, "additionalProperties": False}, fn=lambda: undo_last()),
        dict(name="stop", description="End the fine stage.",
             input_schema={"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"], "additionalProperties": False},
             fn=lambda reason: stop(reason)),
    ]
    run_agent("Run the fine stage.", tools, system=SYSTEM, max_steps=20, effort=effort, name=f"exp28-src{src}-dC1{dC1}-k{k}")
    return E0, R.phase_error(M.to_ab(hid + st["knob"])), st["done"], st["log"]


if __name__ == "__main__":
    src, dC1, k0, k1 = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    effort = sys.argv[5] if len(sys.argv) > 5 else "medium"
    cap = float(sys.argv[6]) if len(sys.argv) > 6 else 2.0
    import mickit.agent as A
    out = []
    for k in range(k0, k1 + 1):
        if A.dollars() > cap:
            print(f"budget ${cap} reached, stopping before draw {k}"); break
        E0, E, why, log = episode(k, src, dC1, effort)
        out.append(dict(k=k, E0=E0, E=E, why=why, log=log))
        print(f"src {src} dC1 {dC1} draw {k}: E {E0:5.1f} -> {E:6.1f}  stop: {why}  spent ${A.dollars():.2f}", flush=True)
    json.dump(out, open(f"align/results/exp28_src{src}_dC1{dC1}_{effort}_{k0}-{k1}.json", "w"), indent=1)
