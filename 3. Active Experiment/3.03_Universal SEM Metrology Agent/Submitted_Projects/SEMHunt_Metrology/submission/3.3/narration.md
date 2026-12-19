# Narration, challenge 3.3

What to say, shot by shot. Generated from `scripts/video/script_33.json` by `scripts/video/build.py`; edit the
JSON, not this file.

Total 417 words. The draft with the synthetic voice runs 2:48.

- Leave about one second of silence between shots, and no long pause inside one.
- Keep the order of ideas inside each shot: the drawings appear when their phrase is spoken.
- If a sentence does not sound like you, change it in the JSON, and keep each cue phrase somewhere in its shot.

## Shot 1: hook (about 25 s in the draft)

This is a simulated electron microscope, and the task is to measure this lens. A script written by an AI agent reported four hundred and twenty-eight microns, in about two seconds. It measured all sixteen quantities of challenge three point three, for fifteen thousand nine hundred and sixteen points out of sixteen thousand. So far it is the only entry to solve all sixteen. No language model ran while the clock did.

*On screen, in order: the frame of the lens-diameter run from the first moment; the lens ringed; its diameter; the time; the score; no language model while the clock ran*

## Shot 2: edge (about 27 s in the draft)

Claude wrote and rehearsed the procedures beforehand. A plain script aligns the column from the instrument's read-outs, then takes one or two frames. The simulator draws every edge along a pixel row, so every column samples it at the same place. The script turns the scan by two or three degrees, as in a slanted-edge test. Averaging along the edge then places it to a fraction of a pixel.

*On screen, in order: the comb fingers of the pitch run; a pixel grid with an edge along a row; the edge turned; one dot per column; a pixel row drawn across the frame*

## Shot 3: buried (about 18 s in the draft)

Widths, gaps and pitches on four chips are all read that way. Buried structures, like this spiral and this bond pad, are imaged at thirty kilovolts with the backscatter detector. These are the choices I'd make at the SEM myself, in about a thousandth of the time.

*On screen, in order: the answer frames of six tasks with their scores; then the buried spiral and the bond pad, with 30 kV and backscatter*

## Shot 4: stripes (about 33 s in the draft)

Two tasks need a height, seen at a tilt. On the public page a tilted wall is smooth. On the server it is striped, because depth is stored in steps of a sixteenth of a micron. The stripes are contours of depth, so two parallel faces carry the same stripes, shifted by their height difference, and that shift is a ruler. In two thirds of my test sessions it gave the height on its own, to about two nanometers.

*On screen, in order: a step and a tilted view; the wall on the public page; the same wall on the server; a staircase of depth steps; then a trench: top face, wall, floor; the stripes of the two faces side by side; the shift*

## Shot 5: grid (about 13 s in the draft)

Every true value sits on a step of the simulator's parameters, so an answer rounded to that step has no error. With rounding switched off, my errors stayed within a quarter of each tolerance.

*On screen, in order: a number line of parameter steps; the true value on a step; my answer beside it, then rounded onto it; a tolerance bar with a quarter filled*

## Shot 6: close (about 28 s in the draft)

What carries over to a real microscope? Turn the scan so edges cross the pixel rows, average along them, and use high voltage with backscatter for buried layers. The stripe ruler and the rounding do not: both depend on this renderer. The split carries over too: a chip fab already runs its microscopes on fixed recipes. Here an AI agent wrote sixteen of them, in two days.

*On screen, in order: three things that carry over, ticked; two that do not, crossed; the split: recipes, written here by an agent*

## Shot 7: next (about 23 s in the draft)

Next, I'd make these protocols a toolkit: an LLM adapts them to new tasks, and a fast decision model, like Gemini Decision 2, picks among them while the clock runs. A faithful simulator makes that cheap, and each shortcut the agent finds shows where it differs from the microscope.

*On screen, in order: what comes next: a toolkit of protocols; an LLM adapts them before the clock; a decision model picks while it runs; what the simulator buys; the repository*
