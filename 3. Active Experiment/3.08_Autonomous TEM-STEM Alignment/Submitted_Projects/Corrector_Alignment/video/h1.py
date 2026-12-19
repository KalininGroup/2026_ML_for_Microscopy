# -*- coding: utf-8 -*-
# 2-minute hackathon video, draft from the pre-event AFM results.
# rewrite the narration once the real challenge and the with/without-literature runs are in.
#   cd video; $env:VID = "h1"; uv run python tts.py; uv run python render.py full h1.mp4
from dsl import *  # noqa: F401,F403

TITLE = "Literature-grounded feedback tuning for AFM"
S = []
problem(1, "1", "Microscopy Hackathon 3 · solo entry")

S.append(title_card(
    "Literature-grounded feedback tuning for AFM", "An agent that reads first, then measures",
    "An atomic force microscope only images well if its feedback loop is tuned. Here, an agent looks up how "
    "experts tune it, then tunes the loop itself on the digital twin.",
    small="Microscopy Hackathon 3 · Dec 2026", chap="Start"))

S.append(scene(
    "The problem: an untuned feedback loop",
    "{p1}The tip follows the surface through a feedback loop with an integral gain, I. {p2}With the gain too low, "
    "the tip lags behind the surface. Here, at I equals point five, the forward and backward scans of the same line "
    "disagree by tens of nanometers. {p3}With the gain too high, the loop oscillates. {p4}Operators usually tune it "
    "by hand, by trial and error.",
    L=[B("Tip height is held by a feedback loop with integral gain **I**", "p1"),
       B("Too low: the tip **lags**, trace and retrace disagree", "p2"),
       B("Too high: the loop **oscillates**", "p3"),
       B("Usually tuned **by hand**", "p4")],
    R=[F("trace", "p2")], split=0.5, chap="Problem"))

problem(2, "2", "Microscopy Hackathon 3 · solo entry")
S.append(scene(
    "Read first, then measure",
    "{r1}The agent starts with the literature, through Valency. {r2}A search for feedback gain tuning finds an autopilot for "
    "frequency-modulation AFM, which computes the feedback gains from the closed-loop response instead of by trial "
    "and error. {r3}Then it measures. The signal is the correlation between trace and retrace on the same line. "
    "{r4}A Gaussian process picks the next gain to try.",
    L=[B("**1.** Search the literature (Valency)", "r1"),
       B("Kuchuk et al., Rev. Sci. Instrum. 86, 103703 (2015): gains from the closed-loop response", "r2"),
       B("**2.** Measure: trace vs retrace on the same line", "r3"),
       B("**3.** A Gaussian process picks the next gain", "r4")],
    R=[F("gain_curve", "r3")], split=0.52, chap="Method"))

problem(3, "3", "Microscopy Hackathon 3 · solo entry")
S.append(scene(
    "Result",
    "{s1}Bayesian optimization found I equals twenty-one point eight in eleven measurements. {s2}The mismatch "
    "dropped from four point six nanometers to one point five, and a brute-force grid agrees. {s3}Past about "
    "thirty, the loop starts to oscillate and the mismatch climbs to eight nanometers. {s4}On the right, the same "
    "area at the lowest and the tuned gain.",
    L=[B("Best gain **I = 21.8**, found in **11** measurements", "s1"),
       B("Mismatch **4.6 nm → 1.5 nm**, matches a full grid", "s2"),
       B("Above I ≈ 30 the loop oscillates (8 nm at I = 60)", "s3")],
    R=[F("scans", "s4")], split=0.38, chap="Result"))

problem(4, "4", "Microscopy Hackathon 3 · solo entry")
S.append(scene(
    "Limits and next step",
    "{l1}This is a digital twin that replays a recorded scan, so the tip-sample physics is simplified. {l2}The "
    "next test is the same agent with and without the literature step, counting how many measurements each one "
    "needs. {l3}On a real instrument, the same loop would run through the vendor's scripting interface.",
    L=[B("Twin replays recorded data: simplified tip-sample physics", "l1"),
       B("Next: with vs without literature, measurements needed", "l2"),
       B("Real instrument: same loop through the vendor API", "l3")],
    chap="Limits"))

SCENES = S
