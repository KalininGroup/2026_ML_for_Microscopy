"""Local cone runs under the server's hidden column state: where does the stigmation land, and what does it cost?

    python scripts/stig_bias.py [cones...]
"""
import sys, random, math, json
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run

A, P, SC, G, GS = (0.5005, 0.204), (0.298, 0.480), (0.207, 0.434), (0.344, 0.035), (0.117, 0.273)


def orient(rng, v):
    a, b = v if rng.random() < 0.5 else v[::-1]
    return [a * rng.choice((-1, 1)), b * rng.choice((-1, 1))]


if __name__ == "__main__":
    cones = [float(x) for x in sys.argv[1:]] or [4.0, 7.0, 10.0, 13.0, 15.0]
    root = "scratch/stig_bias"
    with PageSim(PAGE) as sim:
        for i, cone in enumerate(cones):
            for rep in range(2):
                seed = 3000 + 10 * i + rep
                rng = random.Random(seed)
                hid = {"A0": orient(rng, A), "P0": orient(rng, P), "SC0": orient(rng, SC), "G0": orient(rng, G), "GS0": orient(rng, GS)}
                opts = {"cone_deg": cone, "test_pitch": rng.choice([0.62, 0.68, 0.74, 0.79]), "test_fill": rng.choice([0.50, 0.55, 0.60])}
                r = local_run(sim, "cone-angle", seed, root=root, dust=0.0, hidden=hid, opts=opts)
                c = sim.get()
                e = (c["stigX"] + hid["A0"][0], c["stigY"] + hid["A0"][1])
                fit = r.get("fit") or {}
                print("cone %5.1f A0 (%+.3f,%+.3f) | stig error (%+.4f, %+.4f) |e| %.4f | fit cone %.3f (%.2f %%) blur %.1f rms %.0f gain %.3f rad %.4f (true %.4f)" % (
                    cone, *hid["A0"], *e, math.hypot(*e), fit.get("cone", float("nan")), 100 * (fit.get("cone", float("nan")) / cone - 1), fit.get("blur", 0), fit.get("cost", 0) ** 0.5,
                    fit.get("gain", 0), fit.get("rad", 0), opts["test_pitch"] * opts["test_fill"] / 2), flush=True)
