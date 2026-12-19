# -*- coding: utf-8 -*-
# 2-minute submission video, third cut. c2 plus the head-to-head in the forked official twin
# (align/twinfork: scan tuner 100 on 10/10 seeds at 1 and 2 A, our Ronchigram entry 4/10 and 0/10).
# The twin-film bullet of the Robust scene is dropped for time; the twin scene supersedes it.
# numbers: STATUS.md "Now", figures from figs_c1.py, figs_c2.py and figs_c3.py.
#   cd video; python figs_c2.py; python figs_c3.py; $env:VID = "c3"; python tts.py; python render.py full c3.mp4
from dsl import *  # noqa: F401,F403

TITLE = "Autonomous corrector alignment that knows when to stop"
VOICE = "en-US-AndrewNeural"
RATE = "+20%"
PAD = (0.2, 0.35, 0.3)
S = []


def Bx(text, at):
    """Bullet shown 0.8 s before its words are spoken."""
    return B(text, at + "-0.8")


FOOT = "Microscopy Hackathon 3 · Challenge 3.8"

S.append(title_card(
    "Autonomous TEM and STEM alignment", "From the digital twin to a real gun, and the point where it breaks",
    "We automated both halves of challenge three point eight, found where the standard corrector method fails "
    "on a real gun, and built one that doesn't.",
    small="Microscopy Hackathon 3 · Dec 2026", chap="Start"))

problem(1, "1", FOOT)
S.append(scene(
    "Score on the digital twin",
    "{a1}Officially we score ninety-four; the baseline, forty-seven. "
    "{a2}TEM: our joint Thon-ring fit scores ninety-seven, and holds on forty fresh draws. "
    "{a3}Corrector: the baseline scores zero; ours aligns ten of ten, scoring ninety-one.",
    L=[Bx("Leaderboard **94.0** (baseline 46.8)", "a1"),
       Bx("TEM: joint Thon fit, **97.0**, 10/10; 96.5 on 40 fresh draws", "a2"),
       Bx("Corrector: **90.9**, 10/10 (baseline 0)", "a3")],
    R=[F("eval05", "a1-0.8")], split=0.5, chap="Score"))

problem(2, "2", FOOT)
S.append(scene(
    "How the corrector is aligned",
    "{b1}Coarse: the shadow shift between two Ronchigrams. "
    "{b2}Fine: Thon rings segment by segment, at three to four hundred nanometers. "
    "{b3}Ninety-nine with twelve images, even at five counts per pixel.",
    L=[Bx("Coarse: shadow shift, two defoci (Akima & Yoshida)", "b1"),
       Bx("Fine: local Thon rings per segment (Lupini)", "b2"),
       Bx("**99.2** with 12 images; holds at **5 counts/px**", "b3")],
    R=[F("ronch", "b1-0.8")], split=0.45, chap="Method"))

problem(3, "3", FOOT)
S.append(scene(
    "Where it breaks: a real gun",
    "{c1}But every simulator here, the twin included, assumes a perfect point source. "
    "{c2}Add a real source size: ten of twelve align at half an angstrom, one at one angstrom, none at two. "
    "{c3}The coarse stage fails first, the rings fade into noise. {c4}Real Weizmann frames show no rings, which fits.",
    L=[Bx("Simulators assume a **point source**", "c1"),
       Bx("Aligned: **10/12** at 0.5 Å, **1/12** at 1 Å, **0** at 2 Å", "c2"),
       Bx("Coarse stage fails first; rings fade to noise", "c3"),
       Bx("Real frames: no Thon rings anywhere", "c4")],
    R=[F("coherence", "c1")], split=0.45, chap="Limit"))

problem(4, "4", FOOT)
S.append(scene(
    "The fix: read the whole 4D scan",
    "{d1}So we read the whole 4D scan. Each detector pixel gives a bright-field image, shifted by the gradient "
    "of the aberration function. {d2}Fitting all the shifts gives every aberration at once. {d3}From raw draws: "
    "twelve of twelve at one and two angstroms, eleven at five, where the Ronchigram loop gets none. {d4}The cliff moves from one angstrom to five.",
    L=[Bx("Parallax: each detector pixel's image shifts by **∇W**", "d1"),
       Bx("Fit all shifts at once (overlap-normalized xcorr)", "d2"),
       Bx("**12/12** at 1 and 2 Å, **11/12** at 5 Å (Ronchigram: 1, 0, 0)", "d3"),
       Bx("Cliff moves from **~1 Å** to **5–10 Å**", "d4")],
    R=[F("cliff", "d1")], split=0.5, chap="Fix"))

problem(5, "5", FOOT)
S.append(scene(
    "In the organizers' own twin",
    "{t1}Then we put it in the official twin. Its Ronchigram treats the gun as a point source; we gave it the source size its STEM images already use, and a 4D scan, "
    "checked against our own simulator. {t2}Ten official seeds. Our leaderboard tuner: four aligned at one "
    "angstrom, none at two. {t3}The scan tuner scores a hundred on every seed, at both.",
    L=[Bx("Forked TEM-view: source blur + 4D scan, matches our sim (r = 1.00000)", "t1"),
       Bx("Ronchigram entry: **4/10** at 1 Å, **0/10** at 2 Å", "t2"),
       Bx("Scan tuner: **100** on **10/10** at 1 and 2 Å", "t3")],
    R=[F("twinfork", "t1-0.8")], split=0.5, chap="Twin"))

problem(6, "6", FOOT)
S.append(scene(
    "On a real microscope",
    "{e1}On a real Themis scan with no Thon rings at all, {e2}parallax gives defocus sixty-six nanometers, "
    "every other term under four, in all four quadrants. {e3}An independent filtered scan agrees to one "
    "nanometer. {e4}The same scan maps local defocus: the low tiles sit on the folded foil edges.",
    L=[Bx("Real Themis, 5 counts/px, **no Thon rings**", "e1"),
       Bx("C1 **66.0 nm**; A1, B2, A2 < 4 nm in every quadrant", "e2"),
       Bx("Filtered scan: 65.2 nm. Probe shifts: ±2% over 5 blocks", "e3"),
       Bx("Local defocus map, reproducible to ~2 nm", "e4")],
    R=[F("parallax", "e1-0.8")], split=0.42, chap="Real data"))

problem(7, "7", FOOT)
S.append(scene(
    "Built for a real column",
    "{f1}Blur and scan distortion: still twelve of twelve. {f2}Drift broke it, two of twelve. {f3}Fix: the "
    "corrector is the ruler. One extra scan at a known defocus step calibrates the scan, and all three together "
    "align twelve of twelve.",
    L=[Bx("Blur: no effect. 3% distortion: **12/12**", "f1"),
       Bx("Scan drift: **2/12**", "f2"),
       Bx("Calibration scan at −10 nm, corrector as ruler: **12/12**", "f3")],
    R=[F("scanfix", "f1-0.8")], split=0.5, chap="Robust"))

problem(8, "8", FOOT)
S.append(scene(
    "Safe, and an agent in the loop",
    "{g1}A guard reverts if the rings didn't sharpen. {g2}The instrument layer has step limits, undo and a "
    "dry run. {g3}Claude can run the fine stage, deciding to apply, undo or stop: nine of twelve at half an angstrom. {g4}At two, it sees no "
    "rings and applies nothing.",
    L=[Bx("Guard: revert if the rings did not sharpen", "g1"),
       Bx("Instrument layer: 3 calls, limits, undo, dry run", "g2"),
       Bx("Claude decides: **9/12** at 0.5 Å (3 of 4 held out)", "g3"),
       Bx("2 Å: no rings, **applies nothing**", "g4")],
    R=[F("agent", "g1")], split=0.5, chap="Agent"))

problem(9, "9", FOOT)
S.append(scene(
    "Also submitted, and next",
    "{h1}Plus three side entries: a twin audit, a Thon fit beating the reference, and a calibration by "
    "simulation. {h2}Next: step the spot size on a real column.",
    L=[Bx("3.9 audit: 6 findings, reproducible", "h1"),
       Bx("1.9: Thon fit **91.5** vs reference 75.2", "h1"),
       Bx("3.7: calibration by simulation, 79.2", "h1"),
       Bx("Next: step the spot size on a real column", "h2")],
    chap="Next"))

SCENES = S
