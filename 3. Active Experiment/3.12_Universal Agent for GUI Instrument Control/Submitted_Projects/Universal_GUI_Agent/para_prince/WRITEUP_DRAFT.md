# An agent that runs electron microscopes by looking at the screen (challenge 3.12)

**DRAFT for Pablo and Prince to edit. Not submitted.** Text in [brackets] needs one of you.

## Summary

Every microscope vendor ships a different control program, so an automation written for one does not work on the next.
Our agent uses what they all share: a screen, a mouse and a keyboard. It looks at a screenshot, finds the control it needs
by the meaning of its label, acts, and looks again to check that it worked. It runs one SEM and two TEM simulators with the
same code, in random vendor-like layouts, with docked panels and with floating windows.

## How it works

**Look.** The agent reads the text on the screenshot with a local OCR model (RapidOCR) and finds the shapes of buttons,
fields, panels and images with classical image processing (OpenCV). The result is a list of controls with position, type and
label.

**Act.** A short dictionary says what each vendor calls the same thing (for example "Illumination", "Intensity / Spot size" or "Probe").
The agent opens the right panel from the View menu, whatever its place, and then clicks, drags or types.

**Check.** After each action it takes another screenshot. If nothing changed, it tries another way: click again, close the
window that is in the way, reopen the panel, or read the number again.

Four examples of how it deals with instrument problems, not only with buttons:

- **Focus (SEM).** It raises the magnification, tries several working distances, measures the sharpness of the image at each
  one, refines around the best, and goes back to the original magnification.
- **Beam size (TEM).** The diameter is printed over a noisy live image and is sometimes misread. Since it changes in a straight
  line with the brightness control, the agent takes several readings and keeps only those that agree with one line.
- **Late images (SEM).** After a move, the screen first shows a rough preview. On a busy computer the agent once clicked on
  that preview and missed the particle. Now it waits until the label "preview" or "computing" is gone.
- **Step buttons (TEM).** Many TEM controls have no field to type in. The agent presses, reads how far the value moved, and
  works out how many presses are left.

It uses only the `Screen` methods that the challenge allows. It uses no paid AI service at run time, so a run costs nothing
and no image leaves the computer.

## Results

Score of the official test (0 to 1), and tasks passed. Each cell is one full run with two random layouts.

| Level | Microscope | seed 2026 | seed 7 | seed 31 |
|---|---|---|---|---|
| 1 | SEM | 0.999 (14/14) | 0.998 (14/14) | 0.999 (14/14) |
| 1 | TEM 200 kV | 0.998 (16/16) | 0.998 (16/16) | 0.993 (16/16) |
| 1 | TEM 300 kV | 0.998 (16/16) | 0.998 (16/16) | 0.998 (16/16) |
| 2 | SEM | 0.998 (14/14) | 0.993 (14/14) | 0.996 (14/14) |
| 2 | TEM 200 kV | 1.000 (16/16) | 1.000 (16/16) | 0.999 (16/16) |
| 2 | TEM 300 kV | 0.999 (16/16) | 0.999 (16/16) | 0.999 (16/16) |

- Level 1 has docked panels; level 2 has floating windows that cover each other.
- "Tasks passed" does not include `parse_gui` (listing every control), which gives partial credit and is part of the score.
- All 276 tasks of these 18 runs passed. They are only three seeds, so it can still fail on others.
- Seed 31 was new for the agent: every task passed the first time. Afterwards we used one of its screens to improve the
  control list. For the other two seeds we looked at the failures and fixed them.

## Limits

- The dictionary of control names was written by hand for these simulators. A real vendor program would need more names.
- We have not tried it on a real microscope. [Prince: what would have to change on your SEM? What would worry you?]
- The control list can miss very small buttons whose text touches the border, and controls that are almost off the screen.
- It is careful, not fast: half of the tasks take about half a minute or less, and the longest one took almost four minutes.
- Tested on Windows 11. On Linux (Rocky 8, no screen) we only ran the SEM test, twice with seed 2026: 0.999, 14/14 tasks both times. [Prince: your result?]

## Next steps

- Learn the names of controls from the manuals instead of writing them by hand.
- Ask a vision model for help only when the agent does not find a control.
- Add limits that a real instrument needs, for example never moving the stage without checking the distance to the lens.

## Who did what

[Pablo and Prince to complete.] The code was written with an AI coding assistant. [Confirm the wording.]
