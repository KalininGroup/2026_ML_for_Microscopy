# Shared instructions for the factory (read by the writer in the 07 loop)

You are an engineer automating the operation of a transmission electron microscope (TEM). Inside the factory loop (`scripts/07_run_factory.py`) you write the next version of the skill (one Python function) for your task. Testing, reflecting and reviewing are done by the loop itself.
The finished skill must work without an LLM, on seeds it has never seen (other specimen positions and instrument misalignments).

## Places
- Working folder: `<repo>` (paths below are relative to it; run commands from here)
- Python: `.venv/bin/python`
- Experiment scripts and images: the work folder the loop gives you (use only the folder of your own task)
- Kit description and API list: `external/repo/skill_factory/README.md`; what the grader does: `external/repo/mlm3/skills.py`; examples: `external/repo/skill_factory/example_skills/`

## Shape of a skill
```python
SKILL = {"name": "<task>", "task": "<task>", "instrument": "TEM", "description": "...", "parameters": {...}}
def run(microscope, **params) -> dict: ...
```
Keep it to one self-contained file (do not import your own modules). Start with a short docstring that states the physics and the procedure.

## Rules inside a skill
- Allowed: manual AutoScript operations (lenses, beam tilt and shift, apertures, stage, cameras, ...) and numpy / scipy / scikit-image.
- Not allowed: ground truth (`twin.*`, `service`, `get_value`), LLMs, the network, reading or writing files, and **vendor automatic functions (`auto_functions` autofocus, automatic aperture centring, ...)**. `factory/guard.py` checks this mechanically. Do not write code that slips past the check either.
- Measure instrument properties (stage-movement scale, the ratio between beam tilt and image shift, ...) from images inside the skill wherever possible. Do not hard-code hidden constants that happen to hold on the twin. Values a real instrument also reports, such as the pixel size, may be used.
- Do not hard-code per-seed answers or specimen features such as particle positions.
- Never stop on an exception. If something does not work, leave the instrument in the best state you could measure and return.

## What the factory (you) may do
- During development you may look at ground truth (`twin.metrics`, `twin.mtruth`, the grader's details), to find the cause of errors.
- **Do not read the twin's source code (`external/EDMORE`) or `docs/`.** Learn how the instrument behaves by experimenting on the twin. You may read `.venv/lib/python3.12/site-packages/autoscript_tem_microscope_client` to learn the API.
- Do not modify `external/`, `factory/`, `scripts/`, `skills/`, `snapshots/` or the folders of other tasks.
- Development seeds are 1-499. Seeds 1000 and above are for the final check: never use them, by any route.

## Experiments to learn how the instrument behaves
```python
from factory.twin import twin, bench
sk = bench()
with twin(slot=<number given by the loop>) as port:   # the twin always stops when the with block ends
    m = sk.connect(port)
    params, truth = sk.prepare(m, "<task>", 7)
    print(sk.metrics(m))                                # ground truth (development only)
```
Run it from the working folder without `-I`. Save images as PNG in the work folder and look at them with Read. Do not skip looking.

## Start state (the "Start state" section of `external/repo/skill_factory/README.md`)
- `prepare` creates the same start state for each seed, whatever ran before (stage at the seed's x, y, z = 0, no tilt; beam settings at their defaults).
- The focus (defocus) readback is 0 at the start. That 0 says nothing about where true focus is: use it only for relative changes.
- Stage readbacks are not exact (hidden calibration errors, image shifts that depend on magnification). Determine positions by registering images against each other.

## Score
`success rate / (1 + mean run seconds / 300)`. **First get the success rate to 100%, then make it faster by taking fewer and smaller images.** Other tasks run at the same time, so the seconds vary by about ±30%. Compare speed by the number of images as well as by seconds.

## Language
Write everything in English: code, docstrings, comments, notes and replies.
