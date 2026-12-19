# Boards

A board is an instrument twin plus its scoring rule. Rules below were read from each kit's own README on Dec 16, 2026. **Re-read the kit's README after cloning; if it differs, the kit wins and this file gets corrected.**

## TEM-view (Machine Learning for Microscopy Hackathon 3)

Repo: `https://github.com/Advanced-EM/TEM-view-hackathon-2026` (kit). The simulator is `https://github.com/Advanced-EM/TEM-view`, checked out at the commit named in the kit's `TEMVIEW_COMMIT` file. Needs Node.js 20+ and Python 3.10+.

```python
import temview_kit as tk
tem = tk.connect()
tem.set(mode="tem", specimen="au", kV=200, defocus_nm=-60)
acq = tem.acquire()
tem.profile()
```

### Challenge 2: automatic alignment (P0)

Submit one Python file defining `align(tem, task)`.

| Task | Hidden | Knobs | Budget | Time |
| --- | --- | --- | --- | --- |
| `tem-focus-stig` | defocus offset, 15 to 50 nm two-fold astigmatism | `set(defocus_nm=)`, `aberrations(A1=(nm, deg))` | 60 acquisitions or analyses | 2 min |
| `corrector-ronch` | C1, A1, B2, A2, C3, A3 | `set(defocus_nm=)`, `aberrations(A1=, B2=, A2=, A3=, Cs_um=)` | 150 | 5 min |

- Allowed calls on `tem`: `set`, `command`, `aberrations`, `acquire`, `analyze`, `state`, `step`. Blocked: `score`, `reveal`, `challenge`.
- `task` is `{"id", "target", "task", "budget"}`; `target["df_true_nm"]` is Scherzer focus for the TEM task.
- Score 0 to 100 on true optics; final leaderboard uses secret seeds and averages the two tasks.
- Local scoring: `python evaluate.py my_submission.py --seeds 1-10`.
- Public baseline: about 94 on TEM focus, 0 on the corrector (leaderboard starts near 47).
- Submission imports: numpy, scipy, scikit-image, torch, jax only.
- Strong entries: few acquisitions, robust across seeds, physical reasoning that can be explained, code that would transfer to a real microscope.
- Training data may be generated locally with `tem.challenge(id, seed)` and `tem.reveal()`.

### Challenge 5: sample, instrument or beam? (P0)

90 series (5 frames, 112 x 112, with `stage_nm`); 30 development series are labelled, 60 test series are not. Classes: `sample`, `instrument`, `beam`. Score: macro-F1 x 100, with the specimen-independent cases counted twice. The jury prefers rules that can be explained and an honest "not sure". Read the challenge README for the reported baselines and the submission format before starting.

### Challenges 1, 3, 4 (P2)

Twin vs. reality, analysis against known truth, physics audit. Only if P0 and P1 are done.

## Virtual SEM (P1, needs Franco)

Repo: `https://github.com/daguiam/semtwin-hackathon`. Install: `pip install "semtwin[mcp,gym] @ git+https://github.com/daguiam/semtwin-hackathon"`.

- A server address and a one-time registration key are required. Only Franco can get them. One key per person; never commit it.
- Scored sessions: the score falls with wall-clock time, and thinking time counts. That is why Flight uses pre-built skills and no model calls in the loop.
- `c.session()` is an unscored sandbox. Unattended work uses the sandbox only.
- Auto focus, auto stigmation and auto contrast are locked.

## HU Berlin challenges (P2)

Repo: `https://github.com/christophys/MLM3_Challenges`. Relevant: `skill_factory` (an LLM develops LLM-free skills, scored on unseen seeds), which is this project's Workshop idea stated as a challenge, and the `titan_column` levels. Read the repo before committing time.

## Mock (offline)

`autopilot.instruments.mock.MockScope`. Knobs `defocus_nm`, `stig_x`, `stig_y`. A toy for tests, not physics; never report mock numbers as results.
