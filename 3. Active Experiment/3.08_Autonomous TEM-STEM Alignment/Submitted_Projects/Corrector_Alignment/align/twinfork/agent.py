# Claude runs the whole corrector alignment on our TEM-view fork, choosing its measurement as well as its
# steps. It is not told the source size. It has a ring check (one Lupini pair at +-300 nm, ring match q and
# proposed size), a probe-shift coarse round, a 4D-scan parallax round, apply / discard / undo, and stop.
# The point is the switch: with a real gun the rings are gone, and the agent has to notice that from q and
# take the scan instead. Episode code reads knobs and acquisitions only; score() runs after the agent stops.
# usage: python align/twinfork/agent.py SEEDS SRC [effort] [cap $]     (paid: Claude API)
#        python align/twinfork/agent.py SEEDS SRC plain                (scripted policy, no API, checks the tools)
import sys, json, time, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)  # run.py, mickit and the result paths all assume the repo root
sys.path[:0] = [str(ROOT / "align" / "twinfork"), str(ROOT / "align"), str(ROOT)]
import numpy as np, twinfork as F, measure as M, submission as SUB, lupini as L
import exp27_guard as G
import exp38_parallax_sim as P
from exp33_probe_shift import fit_shift
import run as RUN

RUN.NS, RUN.ST, P.RAD = 24, 5, 10  # the fast fine stage (twinfork_fast.txt: 3/3 at 2 A, 60 s per episode)

# v1 (Dec 16, $2.96 incl. pilot): 28 of 30 aligned (10, 10, 8 at ~0, 1, 2 A). Two faults, both the prompt's:
# it ran ring_check first, from far out, where q is low on any gun, so it blamed coherence even at 0.05 A; and
# "stop when a scan proposes < 1.5" left that last correction unapplied, which at 2 A (where the scan reads
# low) lost seeds 4 and 10 (38, 71). v2 makes q meaningful only after coarse rounds and applies before stopping.
# v2 ($3.50): 2 A 10/10 (chose scan at q 0.052-0.056), but 0.05 A 0/10 and 1 A 2/10: the ring tool's
# correction came from lupini (ronchsim geometry) and falsely converged on the twin. v3: correction from the
# leaderboard fit_pair, q from a 300 nm pair (scripted: q 0.087 / 0.077 / 0.053 at 0.05 / 1 / 2 A; ring tuning
# aligns 2/2, 2/2, 0/2, and at 2 A its proposals still shrink), and a scan must confirm before stopping.
# v3 results (59/60, seeds 1-20) were on the fork before the Dec 17 source-blur fix. v4: the same agent with q
# recalibrated on the fixed fork, seeds 1-2 only (0.088 / 0.084 / 0.079 / 0.062 at 0.05 / 0.7 / 1 / 2 A FWHM,
# results/fixed/qcheck_*), cutoff 0.07 midway between 1 and 2 A; scan cost stated as several minutes.
VERSION = "v4"
Q_CUT = float(os.environ.get("QCUT", 0.07))  # QCUT overrides it for the mis-calibration test; ring contrast cutoff, as in the v4 prompt (calibrated on seeds 1-2 of the fixed fork)
SYSTEM = """You align the probe corrector of a STEM, starting from an unknown misalignment, and you choose how
to measure it. Units: a correction's size is its largest coefficient in units of pi/4 phase at 30 mrad.
Aligned means a residual of about 2.6 or less. Tools, with what each costs on this instrument:
- coarse_round: probe-shift fit of the shadow between Ronchigrams 1.5 A apart (seconds). Good from far out,
  stalls near a residual of about 5-20. Works on any gun.
- ring_check: Thon rings in Ronchigram pairs across a defocus series (seconds). Returns q, the ring contrast at
  300 nm, and the proposed correction. q means nothing before coarse rounds bring sizes below about 20. After
  that, measured on this instrument: q about 0.088 on a coherent gun, 0.084 at a small source, 0.079 at a moderate
  source, 0.062 when the gun is too incoherent; ring tuning converges for q above about 0.07 and not below. Below that its proposals
  can still shrink while the column stays out (false convergence), so do not trust them.
- scan_round: a 4D scan (24x24 probe positions, several minutes); every detector pixel's bright-field image shifts by
  the aberration gradient. Immune to source size, slower. Needs sizes below about 30 first. On an incoherent gun
  it tends to read the residual low, so always apply its correction.
Every round holds its correction until you apply_correction or discard_correction. A real correction shrinks the
next round's size; if the next size grows by more than 2x, undo_last. Pick the method the evidence supports and
say which and why. Whatever method you use, finish with a scan_round as the check: it is the only measurement that
cannot falsely converge. Converged means a scan_round proposes a size below about 1.5: apply it, then stop. If the
check scan reads above about 3, keep going with scan rounds.
You have at most 14 rounds. One sentence of reasoning per step."""


# Ablation (NOQ=1): the same agent without the ring-contrast reading. The prompt keeps the tools and costs but drops
# q and its calibration; ring_check returns only the correction. Shows whether the LLM's choice rests on the
# measurement or on the prompt's description alone. The log keeps q (for the fallback and for analysis).
NOQ = os.environ.get("NOQ") == "1"
if NOQ:
    a = SYSTEM.index("- ring_check:"); b = SYSTEM.index("- scan_round:")
    SYSTEM = SYSTEM[:a] + """- ring_check: Thon rings in Ronchigram pairs across a defocus series (seconds). Returns the proposed correction.
  Ring tuning converges on a coherent gun and not on an incoherent one, where its proposals can still shrink while
  the column stays out (false convergence). This instrument's gun is not specified.
""" + SYSTEM[b:]


def episode(m, sc, sf, policy, effort, name):
    st = dict(knob=np.zeros(10), pending=None, last=None, n=0, log=[], done=None)
    noisy = RUN.Noisy(m)

    def held(kind, c, **extra):
        st["n"] += 1; st["pending"] = c
        size = float(np.max(np.abs(c / L.TU)))
        e = dict(round=st["n"], kind=kind, size=round(size, 2), **extra)
        st["log"].append(e)
        hide = (lambda d: {k: v for k, v in d.items() if k != "q"}) if NOQ else (lambda d: d)
        return json.dumps(dict(hide(e), history=[hide(h) for h in st["log"][:-1]])), []

    def ring_check():
        # correction from the leaderboard fine stage (SUB.fit_pair, median over its defocus set); q only from
        # lupini's segment match at 300 nm. v2 took the correction from G.fit_q too: lupini is set up for
        # ronchsim's detector, and on the twin it shrank to "converged" while the residual stayed large
        # (0 of 10 aligned at 0.05 A, scores 0-72)
        ims, cs = {}, []
        for d in SUB.DS:
            a, b = (SUB.set_knob(m, st["knob"], d), noisy.acquire().image)[1], (SUB.set_knob(m, st["knob"], -d), noisy.acquire().image)[1]
            ims[d] = (a, b); cs.append(SUB.fit_pair(np.asarray(a, float), np.asarray(b, float), d * 10)[0])
        q300 = {}
        for d in (300, -300):
            SUB.set_knob(m, st["knob"], d); q300[d * 10] = noisy.acquire().image
        _, q = G.fit_q(q300, half=48, step=16)  # at 130 nm q reads 0.047 on a coherent gun: no contrast to 2 A
        return held("ring", np.median(cs, 0), q=round(q, 3))

    def coarse_round():
        SUB.set_knob(m, st["knob"], 60)
        d4, stepA = RUN.scan(m, 2, 8, 1)
        f = [RUN.rng.poisson(5 * np.clip(d4[i, j], 0, None)) / 5 for i, j in ((0, 0), (0, 1), (1, 0))]
        pairs = [M.match(f[0], b, half=24, up=50) + (s,) for b, s in
                 ((f[1], (sc * stepA, 0.0)), (f[2], (0.0, sc * stepA)))]
        c = fit_shift(pairs); c[0] -= 600
        return held("coarse", c)

    def scan_round():
        SUB.set_knob(m, st["knob"], 10)
        d4, P.STEP = RUN.scan(m, RUN.NS, RUN.ST, 8, dose=320)
        s, th, q = P.raw(d4, sf)
        c = P.fit_c(s, th, q); c[0] -= 100
        return held("scan", c, match=round(float(np.median(q)), 3))

    def decide(action):
        if st["pending"] is None:
            return "No pending correction.", []
        if action == "apply":
            st["knob"] = st["knob"] - st["pending"]; st["last"] = st["pending"]
        st["log"][-1]["action"] = action; st["pending"] = None
        return f"{action}ed.", []

    def undo_last():
        if st["last"] is None:
            return "Nothing to undo.", []
        st["knob"] = st["knob"] + st["last"]; st["last"] = None
        st["log"].append(dict(action="undo_last"))
        return "Reverted.", []

    def stop(reason):
        st["done"] = reason
        return "Stopped.", []

    def capped(fn):
        return lambda: ("Round limit reached. Call stop.", []) if st["n"] >= 14 else fn()

    def finish_by_rule():
        # The fixed rule the agent's prompt describes: two coarse rounds, one ring check, rings if q >= Q_CUT
        # else scan, then scan rounds until one proposes < 1.5 (round cap 14). Picks up from any state, so it
        # is both the "rule" baseline (from the start) and the agent's fallback when the API fails or the
        # agent ends without calling stop: steps already taken are not repeated, a pending correction is dropped.
        if st["pending"] is not None: decide("discard")
        applied = [e.get("kind") for e in st["log"] if e.get("action") == "apply"]
        for _ in range(max(0, 2 - applied.count("coarse"))): coarse_round(); decide("apply")
        qs = [e["q"] for e in st["log"] if "q" in e]
        rings = applied.count("ring")
        if qs: q = qs[-1]
        else:
            ring_check(); q = st["log"][-1]["q"]
            if q >= Q_CUT and "scan" not in applied: decide("apply"); rings += 1
            else: decide("discard")
        if q >= Q_CUT and rings < 2 and "scan" not in applied:
            for _ in range(2 - rings): ring_check(); decide("apply")
        while st["n"] < 14:
            scan_round(); size = st["log"][-1]["size"]; decide("apply")
            if size < 1.5: break
        how = f"rule: q {q:.3f}, {'rings' if q >= Q_CUT else 'scan'}"
        st["done"] = how if st["done"] is None else st["done"]
        return how

    if policy == "plain":
        # the decision the agent should reach: check rings once, then coarse x4 and scan x2 regardless
        for _ in range(3): coarse_round(); decide("apply")
        for _ in range(2): print(ring_check()[0][:90]); decide("apply")
        st["done"] = "scripted"
    elif policy == "qcheck":
        # calibration only: ring contrast after the two coarse rounds the agent normally runs first
        for _ in range(2): coarse_round(); decide("apply")
        ring_check(); decide("discard")
        st["done"] = f"q {st['log'][-1]['q']:.3f}"
    elif policy == "rule":
        finish_by_rule()
    elif policy == "rulepolish":
        # the rule, then joint_polish on Ronchigrams at its result (scripted; not offered to the agent)
        from joint_polish import joint_polish
        st["done"] = finish_by_rule()
        def image_at(k, dc=0):
            SUB.set_knob(m, k, dc)
            return np.asarray(noisy.acquire().image, dtype=float)
        st["knob"] = st["knob"] - joint_polish(image_at, st["knob"], RUN.PDS)
    else:
        from mickit.agent import run_agent
        empty = {"type": "object", "properties": {}, "additionalProperties": False}
        tools = [
            dict(name="ring_check", description="Thon-ring measurement from a +-300 nm Ronchigram pair.", input_schema=empty, fn=capped(ring_check)),
            dict(name="coarse_round", description="Probe-shift shadow fit, good from far out.", input_schema=empty, fn=capped(coarse_round)),
            dict(name="scan_round", description="4D-scan parallax fit, immune to source size, about 30 s.", input_schema=empty, fn=capped(scan_round)),
            dict(name="apply_correction", description="Apply the pending correction.", input_schema=empty, fn=lambda: decide("apply")),
            dict(name="discard_correction", description="Drop the pending correction.", input_schema=empty, fn=lambda: decide("discard")),
            dict(name="undo_last", description="Revert the last applied correction.", input_schema=empty, fn=undo_last),
            dict(name="stop", description="End the alignment.", fn=stop,
                 input_schema={"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"], "additionalProperties": False}),
        ]
        try:
            run_agent("Align the corrector.", tools, system=SYSTEM, max_steps=40, effort=effort, name=name)
        except Exception as e:
            st["fallback"] = f"API failure ({type(e).__name__})"
        if st["done"] is None:
            # the API failed, or the agent ran out of steps or ended without stop: a deterministic finish,
            # so the instrument is never left half aligned
            st.setdefault("fallback", "agent ended without stop")
            st["done"] = f"fallback after {st['fallback']}: " + finish_by_rule()
    SUB.set_knob(m, st["knob"])
    return st


if __name__ == "__main__":
    a, b = map(int, sys.argv[1].split("-")); src = float(sys.argv[2])
    policy = sys.argv[3] if len(sys.argv) > 3 else "medium"
    cap = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
    m = F.connect(); prof = m.profile()
    sc, sf = RUN.calibrate(m)
    out = []
    for s in range(a, b + 1):
        if policy not in ("plain", "rule", "rulepolish", "qcheck"):
            import mickit.agent as A
            if A.dollars() > cap:
                print(f"budget ${cap} reached before seed {s}"); break
        m.set(kV=RUN.KV); m.challenge("corrector-ronch", seed=s)
        m.set_profile(dict(prof, sourceSize=src)); m.aberrations(Cs_um=0)
        t0 = time.time()
        st = episode(m, sc, sf, policy, None if policy in ("plain", "rule", "rulepolish", "qcheck") else policy, f"twinagent-src{src}-s{s}")
        r = m.score(); m.end_challenge()
        kinds = "".join(e.get("kind", "u")[0] + ("+" if e.get("action") == "apply" else "") for e in st["log"])
        extra = "" if policy in ("plain", "rule", "rulepolish", "qcheck") else f"  spent ${A.dollars():.2f}"
        print(f"src {src} seed {s}: score {r['score']:3d} success {r['success']}  {time.time() - t0:.0f} s  rounds {kinds}  stop: {st['done']}{extra}", flush=True)
        out.append(dict(seed=s, score=r["score"], success=r["success"], log=st["log"], why=st["done"]))
    json.dump(out, open(f"align/results/twinagent_{VERSION}{'_noq' if NOQ else ''}_src{src}_{policy}_{a}-{b}.json", "w"), indent=1)
