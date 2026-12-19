# -*- coding: utf-8 -*-
# 2-minute submission video, fourth cut. c3 plus: leaderboard 96.7 with 28 images (eval06), the agent choosing its
# method (v3, 29/30), the real-data agent, the twin's drift and 3 A results, and the film-bias finding.
# The c3 "Method" and "Safe" scenes are folded into "Score" and "Honest" for time.
# numbers: STATUS.md "Now" and align/NOTEBOOK.md; figures from figs_c1.py, figs_c2.py, figs_c3.py, figs_c4.py.
#   cd video; python figs_c2.py; python figs_c3.py; python figs_c4.py; $env:VID = "c4"; uv run python tts.py; uv run python render.py full c4.mp4
from dsl import *  # noqa: F401,F403

TITLE = "Corrector alignment that survives a real electron gun"
VOICE = "en-US-AndrewNeural"
RATE = "+10%"
PAD = (0.2, 0.35, 0.3)
S = []

# twin results at 3 A with the coarser scan round and the 28-image Ronchigram entry (align/results/twinfork_final.txt)
T3 = "9 of 10"
T3_SAY = "nine of ten"


def Bx(text, at):
    """Bullet shown 0.8 s before its words are spoken."""
    return B(text, at + "-0.8")


FOOT = "Microscopy Hackathon 3 · Challenge 3.8"

S.append(title_card(
    "Autonomous TEM and STEM alignment", "From the digital twin to a real gun, and the point where it breaks",
    "Leaderboard ninety-six point seven, with twenty-eight images. Then we found where the standard corrector "
    "method fails on a real gun, and built one that doesn't.",
    small="Microscopy Hackathon 3 · Dec 2026", chap="Start"))

problem(1, "1", FOOT)
S.append(scene(
    "Score on the digital twin",
    "{a1}On the official evaluation the baseline scores forty-seven. "
    "{a2}Corrector: ninety-six, every seed aligned, with twenty-eight of the hundred and fifty images allowed. "
    "{a3}One linear fit reads every aberration, coarse stage first. "
    "{a4}TEM: our own Thon-ring fit, ninety-seven.",
    L=[Bx("Leaderboard **96.7** (baseline 46.8)", "a1"),
       Bx("Corrector **96.3**, 10/10, **28 of 150 images**", "a2"),
       Bx("Shadow shift = ∇W: all terms in one fit, coarse then fine", "a3"),
       Bx("TEM: joint Thon-ring fit, **97.0**", "a4")],
    R=[F("eval06", "a1-0.8")], split=0.5, chap="Score"))

problem(2, "2", FOOT)
S.append(scene(
    "Where it breaks: a real gun",
    "{c1}But Ronchigram simulators, the twin included, assume a point source. "
    "{c2}In ours, with a real source size, one in twelve aligns at one angstrom, none at two. "
    "{c3}Real frames show no rings.",
    L=[Bx("Ronchigrams simulated from a **point source**", "c1"),
       Bx("Aligned: **10/12** at 0.5 Å, **1/12** at 1 Å, **0** at 2 Å", "c2"),
       Bx("Real frames: no Thon rings anywhere", "c3")],
    R=[F("coherence", "c1")], split=0.45, chap="Limit"))

problem(3, "3", FOOT)
S.append(scene(
    "The fix: read the whole 4D scan",
    "{d1}So we read the whole 4D scan. Each detector pixel's image shifts by the "
    "aberration gradient; a blurry source cannot move it. {d2}In simulation the cliff moves from "
    "one angstrom to five.",
    L=[Bx("Parallax: each detector pixel's image shifts by **∇W**", "d1"),
       Bx("Cliff moves from **~1 Å** to **5–10 Å**", "d2")],
    R=[F("cliff", "d1")], split=0.5, chap="Fix"))

problem(4, "4", FOOT)
S.append(scene(
    "In the organizers' own twin",
    "{t1}Then the organizers' twin, given the source size its STEM images already use, and a 4D scan. {t2}Ten official seeds. Our Ronchigram entry: six aligned at one "
    f"angstrom, none at two. {{t3}}The scan tuner: a hundred on every seed, in a minute each, and {T3_SAY} at three.",
    L=[Bx("Twin + its own source size + a 4D scan (r = 1.00000 vs our sim)", "t1"),
       Bx("Ronchigram entry: **6/10** at 1 Å, **0/10** at 2 Å", "t2"),
       Bx(f"Scan tuner: **100** on 10/10 at 1 and 2 Å, **60 s**; {T3} at 3 Å", "t3")],
    R=[F("twinfork", "t1-0.8")], split=0.5, chap="Twin"))

problem(5, "5", FOOT)
S.append(scene(
    "An agent that picks the method",
    "{g1}Claude runs the alignment, not told the gun. {g2}Where the rings hold, "
    "it tunes on them; where they don't, it scans. {g3}Twenty-nine of thirty aligned, and on the one "
    "it missed, it stopped and said so.",
    L=[Bx("Claude chooses rings or scan, **not told** the source size", "g1"),
       Bx("Rings at ~0 and 1 Å, scan at 2 Å; always a scan check", "g2"),
       Bx("**29/30** aligned; the miss: \"NOT converged\"", "g3")],
    R=[F("agent3", "g1-0.8")], split=0.5, chap="Agent"))

problem(6, "6", FOOT)
S.append(scene(
    "On a real microscope",
    "{e1}On a real Themis scan with no Thon rings, {e2}parallax gives defocus sixty-six nanometers, everything else "
    "under four, and the filtered recording agrees. {e3}Given the same data, Claude rejects the rings, trusts "
    "parallax, and finds the height step in the foil.",
    L=[Bx("Real Themis, 5 counts/px, **no Thon rings**", "e1"),
       Bx("C1 **66.0 nm**; A1, B2, A2 < 4 nm; filtered scan agrees", "e2"),
       Bx("Claude reproduces it: rings out, parallax in, height step found", "e3")],
    R=[F("parallax", "e1-0.8")], split=0.42, chap="Real data"))

problem(7, "7", FOOT)
S.append(scene(
    "Built for a real column, honestly",
    "{f1}Drift breaks a scan; one extra scan at a known defocus step calibrates it: nine of ten in the twin. "
    "{f2}And the twin's one fixed film leaves the same small error on every seed. Learning it would add seven points "
    "and transfer to no microscope, so we didn't. {f3}Settings were chosen on random films.",
    L=[Bx("Drift: 3/10 → **9/10** with a calibration scan", "f1"),
       Bx("Fixed film = constant offset: **+7 points we left untaken**", "f2"),
       Bx("Settings chosen on random films, not the twin", "f3")],
    R=[F("scanfix", "f1-0.8")], split=0.5, chap="Honest"))

problem(8, "8", FOOT)
S.append(scene(
    "Also submitted, and next",
    "{h1}Plus three side entries. {h2}Next: step the spot size on a real column.",
    L=[Bx("3.9 audit: twin findings, reproducible", "h1"),
       Bx("1.9: Thon fit **91.5** vs reference 75.2", "h1"),
       Bx("3.7: calibration by simulation, 79.2", "h1"),
       Bx("Next: step the spot size on a real column", "h2")],
    chap="Next"))

SCENES = S
