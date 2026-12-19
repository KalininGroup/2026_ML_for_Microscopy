# Dashboard design direction

Who uses it: experimenters who are not programmers. They pick a measurement, start a dry run, watch it,
and judge whether the answer can be trusted.

**The screen's job.** The Run view answers one question: *what did the agent measure, and should I trust it?*
Everything is ordered by that: task → steps → answer → evidence (image, steps, confidence) → counts →
technical details. History answers *how well does the method work across samples?*

The rules below combine three public design skills: anti-slop (miqdadbadjuber/anti-slop), impeccable
(pbakaus/impeccable, "Operate" mode for apps and dashboards) and taste-skill (Leonxlnx/taste-skill). Where
they are written for landing pages, only the parts that fit a working tool are used.

## Hierarchy
- One primary element per view: the **Answer** (the only `st.metric`). Everything else is a sentence with
  units, not a stat tile. All three skills reject the "big number + small label + supporting stat tiles"
  template, and taste-skill puts numbers in sentences with their unit.
- Headings name a thing in a few words ("Microscope image", "Steps so far"), in sentence case. No eyebrows,
  no emoji, no numbered sections.
- No box in a box: no bordered cards around groups. Expanders hold optional detail one level deep.

## Colour
- Interface neutral (Streamlit light and dark themes). **One accent, `#2f6fc0`**, set in
  `.streamlit/config.toml`, for the primary button, focus, links and the current step. Streamlit's default
  red is not used: in a lab tool red means error.
  Contrast: 5.05:1 on white, about 3.5:1 on the dark background (#171614), white label on it 5.05:1.
- Chart steps (`data.STEP_STYLE`): orange `#b8620b`, green `#2e7d4f`, rose `#b0406e`, grey `#6b6b6b`. All
  have relative luminance 0.10 to 0.30, so each clears 3:1 against both backgrounds (WCAG 1.4.11). Each
  step also has its own marker shape, so colour is never the only cue. No violet (taste-skill).
- Status is never colour alone: steps read "(done)" / "(now)"; pass/fail are words. `tests/test_dashboard.py`
  checks the contrast and the distinct shapes.

## Type
- Streamlit's Source Sans, one family. No custom fonts: impeccable's Operate mode accepts a familiar sans for
  product UI, and Source Sans is on none of the skills' "default AI font" lists.
- Text people read is body size (16 px). `st.caption` (14 px, muted) is only for metadata: ids, the chart's
  dashed-line note, the image's field of view.
- Scientific notation as people write it (`2.16 × 10⁻¹⁰ C`), lengths in nm / µm / mm.

## Copy
- Buttons are a verb and what you get: **Start run**, **Test on 4 samples**. Exactly one filled button.
- Every empty, loading and error state says why and what to do next (anti-slop R-27), for example "No image
  yet: the microscope has not taken a frame in this run."; a failed run names the likely cause (missing
  keys) and shows the program's last lines.
- No invented numbers: the true value is shown only when the trace records it; until then the page says
  the answer cannot be checked (anti-slop R-17, R-38).
- No em dashes, no filler words, no exclamation marks.

## Controls
- Every control does something real (anti-slop R-26). Removed: the refresh-rate slider (the live view
  refreshes every second, the TASK.md target) and Streamlit's "Deploy" button and developer menu
  (`client.toolbarMode = "minimal"`).
- Dark mode works in both directions and keeps the open run (anti-slop R-34).
- No decorative motion. The only movement is the live view updating.

## Deliberate deviations
- Image captions stay (taste-skill bans them on landing pages): for a micrograph the caption is data
  (field of view, magnification, focus), and the scale bar is drawn on the frame.
- No custom CSS on Streamlit internals: it breaks between Streamlit versions. Tabular numerals and
  spacing tokens from the skills are therefore not applied.
