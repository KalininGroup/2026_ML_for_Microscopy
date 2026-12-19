# Claude characterizes the real Weizmann Themis probe from its 4D-STEM recordings, choosing which measurement to
# trust. No instrument to steer (the hackathon has none), so this is the read-only half of the loop: the same
# decision the twin agent makes (are there rings? which measurement holds?), on real data. Tools run our own
# scripts live on the recordings and return what they print (and the ring mosaic as an image):
#   ring_segments  exp25: summed 48 px segment power spectra over 900 frames (Thon rings, if any)
#   probe_shift    exp34: shadow shift between neighbouring probe positions, five scan blocks, both mirror fits
#   parallax       exp37: tilt-corrected bright field over the whole scan, four quadrants, both mirror fits
# Two recordings of the same area: unfiltered and zero-loss filtered.
# usage: python align/wz_agent.py [effort] (paid: Claude API)
import sys, subprocess, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from mickit.agent import run_agent, dollars

DIR = "data/weizmann_17041454/extract/2025Jan02_carbon_goldNP/"
FILES = {"unfiltered": DIR + "ELA_NonFiltered_DoubleLayer.prz", "zero_loss": DIR + "ELA_ZLP_DoubleLayer.prz"}
SCRIPTS = {"ring_segments": "align/exp25_wz_segments.py", "probe_shift": "align/exp34_wz_probe_shift.py",
           "parallax": "align/exp37_wz_parallax.py"}

SYSTEM = """You are characterizing the probe aberrations of a real aberration-corrected STEM (Thermo Fisher Themis,
200 kV) from two recordings of the same amorphous-carbon area: 4D-STEM scans with a deliberately defocused probe,
about 5 counts per detector pixel. One recording is unfiltered, one zero-loss energy filtered. You have three
measurement tools; each runs on one recording and returns its printed result:
- ring_segments: Thon rings in local Ronchigram segments (the classic ring-based method). Returns an image mosaic
  of summed segment spectra.
- probe_shift: the shadow shift between neighbouring probe positions in five scan blocks; fits the aberrations
  per block, for both possible detector mirror conventions.
- parallax: every detector pixel's bright-field image over the scan shifts by the aberration gradient; fits the
  whole field and four quadrants, for both mirror conventions.
A mirrored fit cannot be told apart from the unmirrored one by its residual; decide which is physical and say why.
Decide which measurements are valid on this data, cross-check them against each other and between the two
recordings, then call report with: the method you trust, defocus C1, two-fold A1, coma B2, three-fold A2 and C3,
each with an uncertainty from the spread you saw, and anything the data says about the specimen. Be concise."""


def run(tool, recording):
    out = subprocess.run([sys.executable, SCRIPTS[tool], FILES[recording]], capture_output=True, text=True,
                         env=dict(os.environ, PYTHONUTF8="1"))
    text = "\n".join(l for l in out.stdout.splitlines() if "Warn" not in l)[-6000:] or out.stderr[-2000:]
    if tool == "ring_segments":
        return text or "mosaic written", [open("align/results/exp25_wz_segments.png", "rb").read()]
    return text, []


REPORT = {}
rec = {"type": "object", "properties": {"recording": {"type": "string", "enum": list(FILES)}},
       "required": ["recording"], "additionalProperties": False}
tools = [dict(name=t, description=d, input_schema=rec, fn=lambda recording, t=t: run(t, recording)) for t, d in (
    ("ring_segments", "Thon-ring mosaic of local segment spectra."),
    ("probe_shift", "Probe-shift aberration fit in five scan blocks, both mirror conventions."),
    ("parallax", "Parallax (tilt-corrected bright field) fit, full field and quadrants, both mirror conventions."))]
tools.append(dict(name="report", description="Final characterization.",
                  input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"], "additionalProperties": False},
                  fn=lambda text: (REPORT.update(text=text) or "Recorded.", [])))

if __name__ == "__main__":
    effort = sys.argv[1] if len(sys.argv) > 1 else "medium"
    run_agent("Characterize this instrument's probe aberrations.", tools, system=SYSTEM, max_steps=20, effort=effort, name="wz-agent")
    Path("align/results/wz_agent_report.md").write_text(REPORT.get("text", "(no report)"), encoding="utf-8")
    print(f"\nREPORT\n{REPORT.get('text')}\nspent ${dollars():.2f}")
