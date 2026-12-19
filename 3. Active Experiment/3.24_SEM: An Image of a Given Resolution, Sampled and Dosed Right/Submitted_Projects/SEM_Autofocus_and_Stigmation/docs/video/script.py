"""Narration, one line per scene; make_video.py pairs scene i with the slide or live-screen scene of the same key.

Structure: title and problem (~10 s) · schematic of the approach, one stage highlighted per line (~40 s) ·
live operator screen of one scored run (~60 s) · next steps (~15 s).
{real_*} and {twin_*} fields are filled from results/*.csv (held-out seeds 70-199) at build time.
"""

SCENES = [
    ('title',
     'Perturb. Fit. Expose. Scanning electron microscope, SEM, setup in one simulated second.'),
    ('task',
     'The task: from a defocused, astigmatic start, one sharp frame at a contrast-to-noise ratio, CNR, of five, fast.'),
    ('schem_perturb',
     'No search. Perturb: image pairs at known working-distance offsets; in an SEM, working distance sets focus.'),
    ('schem_fit',
     'Fit: the probe optical transfer function, OTF, fitted to the power spectra, gives defocus and astigmatism. A guard adds a pair if uncertain.'),
    ('schem_correct',
     'Correct: focus, then one stigmator step.'),
    ('schem_expose',
     'Expose: the Rose criterion, signal five times the noise, sets the dose and the fastest allowed scan.'),
    ('schem_profiles',
     'Held-out on the twin simulator: {twin_pass}, score {twin_score}. With real currents: {real_pass}, {real_score}.'),
    ('perturb',
     'Now the live run on the twin. Coarse pair at plus and minus six micrometers. Fine pair at plus and minus zero point six, centred on the coarse estimate.'),
    ('fit',
     'The power spectra of the fine pair: the long axis turns between the two frames. That is two-fold astigmatism. The OTF fit returns focus and astigmatism. No focus sweep.'),
    ('focus',
     'Working distance to the fitted focus. Residual two-fold astigmatism.'),
    ('stig',
     'One stigmator step from the response matrix. Corrected.'),
    ('expose',
     'Rose criterion: thirty nanoamps at scan rate two. Final frame: zero point seven nanometers, under the two-nanometer target. One second of simulated instrument time.'),
    ('outlook',
     'Next: a full probe model, in-situ contrast measurement, real-tool settle times and hysteresis-safe focusing, then the real Gemini SEM.'),
]
