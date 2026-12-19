# -*- coding: utf-8 -*-
# 2-minute submission video, challenge 3.8. score first, then the coherence result as the second act.
# numbers: leaderboard from align/results/eval05.txt; coherence from align/LOG.md (exp26, exp29 v3).
#   cd video; $env:VID = "c1"; python tts.py; python render.py full c1.mp4
from dsl import *  # noqa: F401,F403

TITLE = "Autonomous corrector alignment, and where it stops working"
S = []
problem(1, "1", "Microscopy Hackathon 3 · Challenge 3.8")

S.append(title_card(
    "Autonomous TEM and STEM alignment", "Our own methods on both tasks, and a test on a real gun",
    "Before every session, a microscope has to be aligned: focus, astigmatism, and for a corrected STEM, a dozen "
    "aberrations. We automated both halves of the challenge, then asked when the method stops working.",
    small="Microscopy Hackathon 3 · Dec 2026", chap="Start"))

S.append(scene(
    "Score on the digital twin",
    "{a1}On the official evaluation, our submission scores ninety-four on the leaderboard, against forty-seven for "
    "the organizers' baseline. {a2}The TEM half fits Thon rings jointly over a defocus series and scores ninety-seven. "
    "{a3}The corrector half had no working baseline at all. Ours reads the aberrations off the Ronchigram, in two stages, "
    "and aligns ten of ten episodes, scoring ninety-one.",
    L=[B("Leaderboard **94.0** (baseline 46.8)", "a1"),
       B("TEM focus and stigmation: **97.0**, 10 of 10", "a2"),
       B("Corrector from the Ronchigram: **90.9**, 10 of 10 (baseline 0)", "a3")],
    R=[F("eval05", "a1")], split=0.5, chap="Score"))

problem(2, "2", "Microscopy Hackathon 3 · Challenge 3.8")
S.append(scene(
    "How the corrector is aligned",
    "{b1}A coarse stage compares two Ronchigrams five nanometers apart in defocus and fits the shadow shift. "
    "{b2}A fine stage fits local Thon rings in small segments of the Ronchigram, at three to four hundred nanometers. "
    "{b3}With shot noise down to five counts per pixel, the dose of real 4D-STEM frames, it still aligns every film.",
    L=[B("Coarse: shadow shift between two defoci (Akima & Yoshida)", "b1"),
       B("Fine: local Thon rings per segment (Lupini)", "b2"),
       B("Aligns at **5 counts/px**, the dose of real frames", "b3")],
    R=[F("ronch", "b1")], split=0.45, chap="Method"))

problem(3, "3", "Microscopy Hackathon 3 · Challenge 3.8")
S.append(scene(
    "When does it stop working?",
    "{c1}Simulators, the twin included, assume a perfectly coherent point source. A real gun is not. "
    "{c2}We added source size and energy spread and ran the full loop. Up to half an angstrom it aligns ten of twelve "
    "films. At one angstrom, one. {c3}The coarse stage breaks first, and past two angstroms the loop runs away. "
    "{c4}Real Weizmann frames at this dose show no Thon rings, which fits.",
    L=[B("Simulators assume a **point source**", "c1"),
       B("Aligned: **10 of 12** at 0.5 Å, **1 of 12** at 1 Å", "c2"),
       B("Coarse stage diverges first; past 2 Å the loop runs away", "c3"),
       B("Real frames: no Thon rings, consistent", "c4")],
    R=[F("coherence", "c2")], split=0.45, chap="Limit"))

problem(4, "4", "Microscopy Hackathon 3 · Challenge 3.8")
S.append(scene(
    "An agent in the loop",
    "{e1}Claude runs the fine stage's decisions: apply a correction, discard it, undo it, or stop. The image "
    "processing stays in plain code. {e2}On one run, the proposed step shrank from thirty-seven to seven to one, while "
    "the rings sharpened, and Claude stopped: converged. {e3}At half an angstrom it aligns nine of twelve films, four of "
    "them never seen while writing its instructions. {e4}At two angstroms it finds no rings, and applies nothing.",
    L=[B("Claude decides: **apply, discard, undo, stop**", "e1"),
       B("“Size shrank 36.7 → 7.3 → 1.25 while q rose: converged”", "e2"),
       B("0.5 Å: **9 of 12** aligned (plain loop 10)", "e3"),
       B("2 Å: no rings, **applies nothing**", "e4")],
    R=[F("agent", "e2")], split=0.5, chap="Agent"))

problem(5, "5", "Microscopy Hackathon 3 · Challenge 3.8")
S.append(scene(
    "Making it safe, and next step",
    "{d1}So the loop checks itself. If the Thon rings did not sharpen after the coarse stage, it reverts and stops, "
    "instead of driving the column out. Point-source runs are unaffected. {d2}It talks to the instrument through three "
    "calls, with step limits, undo, and a dry run. {d3}On a real microscope, the first test is to step the spot size "
    "and watch the rings disappear.",
    L=[B("Guard: revert if rings did not sharpen", "d1"),
       B("Instrument layer: 3 calls, step limits, undo, dry run", "d2"),
       B("Next: vary spot size on a real column", "d3")],
    chap="Next"))

SCENES = S
