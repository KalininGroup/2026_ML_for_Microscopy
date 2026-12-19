# -*- coding: utf-8 -*-
# dry run video: TEM-view corrector-ronch baseline
#   cd video; $env:VID = "dr1"; uv run ... python tts.py; ... python render.py full dr1.mp4
from dsl import *  # noqa: F401,F403

TITLE = "Image-only probe-corrector tuning"
S = []
problem(1, "1", "Microscopy Hackathon 3 · dry run")

S.append(title_card(
    "Tuning a probe corrector from the Ronchigram alone", "Dry run on the TEM-view digital twin",
    "A probe corrector drifts, and the knob readings stop telling the truth. Can a search tune it back using "
    "only the image an operator looks at?",
    small="Microscopy Hackathon 3 · Dec 2026", chap="Start"))

S.append(scene(
    "The problem: hidden aberrations",
    "{p1}The twin hides six aberrations: defocus, two-fold astigmatism, coma, three-fold, spherical and four-fold. "
    "{p2}Every seed starts at a score of zero, with up to one point six microns of coma. {p3}The score comes from "
    "the true optics: the largest phase error inside a thirty milliradian cone. Seventy-five or more counts as "
    "aligned.",
    L=[B("Six hidden aberrations: C1, A1, B2, A2, C3, A3", "p1"),
       B("Every seed starts at score **0**", "p2"),
       B("Scored from the true optics; **75+** is aligned", "p3")],
    R=[F("ronch", "p2")], split=0.4, chap="Problem"))

problem(2, "2", "Microscopy Hackathon 3 · dry run")
S.append(scene(
    "Method: flatten the center, low orders first",
    "{m1}A flat, featureless center means small aberrations there, so the metric is the image gradient inside a "
    "disc. {m2}Setting the knobs to the hidden values drives it to exactly zero, so the metric points the right "
    "way. {m3}Low orders dominate near the center. The search tunes defocus and astigmatism on a ten milliradian "
    "disc, {m4}adds coma and three-fold at twenty, then everything at thirty.",
    L=[B("Metric: image gradient inside a disc", "m1"),
       B("Exactly **0** at the true optimum", "m2"),
       B("C1, A1 at 10 mrad", "m3"),
       B("+ B2, A2 at 20 mrad, then all at 30", "m4")],
    chap="Method"))

problem(3, "3", "Microscopy Hackathon 3 · dry run")
S.append(scene(
    "Result over eight seeds",
    "{r1}From zero on every seed, the median score is fifty-nine, and three of eight pass. {r2}Each seed takes "
    "about nineteen hundred images and two minutes. {r3}Seed eight stalls with eighty-six nanometers of coma: the "
    "metric can trade one aberration for another.",
    L=[B("Median score **59**, 3 of 8 aligned", "r1"),
       B("~1,900 images, ~2 min per seed", "r2"),
       B("Seed 8 stalls: 86 nm of coma left", "r3")],
    R=[F("ronch_scores", "r1")], split=0.45, chap="Result"))

problem(4, "4", "Microscopy Hackathon 3 · dry run")
S.append(scene(
    "Limits and next step",
    "{l1}The twin has no drift or noise, and images are free. A real corrector would not allow nineteen hundred "
    "of them. {l2}The next step is to measure coma and three-fold from the local magnification of the "
    "Ronchigram, instead of searching blind.",
    L=[B("No drift or noise; images are free here", "l1"),
       B("Next: measure B2 and A2 from local magnification", "l2")],
    chap="Limits"))

SCENES = S
