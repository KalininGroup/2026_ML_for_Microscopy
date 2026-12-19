"""Local twin of a server cone session under the server's hidden column state, same solver settings.
    python scripts/cone_twin_sharp.py <out root> <cone deg> <pitch> <fill> [seed]"""
import sys, random
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt import harness
from stig_bias import orient, A, P, SC, G, GS

root, cone, pitch, fill = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 4001
with PageSim(PAGE) as sim:
    rng = random.Random(seed)
    hid = {"A0": orient(rng, A), "P0": orient(rng, P), "SC0": orient(rng, SC), "G0": orient(rng, G), "GS0": orient(rng, GS)}
    r = harness.local_run(sim, "cone-angle", seed, root=root, dust=0.0, hidden=hid, opts={"cone_deg": cone, "test_pitch": pitch, "test_fill": fill})
    f = r.get("fit") or {}
    print("local cone %.1f pitch %.2f fill %.2f | fit cone %.3f rad %.4f blur %.1f rms %.0f gain %.3f | %s" % (cone, pitch, fill, f.get("cone", 0), f.get("rad", 0), f.get("blur", 0), f.get("cost", 0) ** 0.5, f.get("gain", 0), r.get("reason")))
