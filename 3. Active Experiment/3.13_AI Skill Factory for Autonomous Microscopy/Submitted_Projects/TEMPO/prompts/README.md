# Prompts

| File | Origin | Used by |
|---|---|---|
| `_kernel_rules.txt` | **Verbatim historical** (Refined `synthesize.py: BASE`) | prefix of every kernel-generation prompt |
| `generate_<task>.txt` | **Verbatim historical** (Refined `synthesize.py: TASKS`, `focus_prompt.txt`) | `factory generate` |
| `propose.txt`, `diagnose.txt`, `repair.txt`, `optimize.txt`, `review.txt`, `parameter_repair.txt` | **New in this repository**; NOT yet exercised against the live API | `factory repair`, `factory run` |

Template variables are written `{{name}}`. The historical prompts contain *task-specific human knowledge* (for example the
calibrated blur/size constants in `generate_find_particles.txt`); the repair prompts do **not** contain hand-written
per-task hints - the historical runs did, and the metadata marks those attempts as human-guided.
The model's reply is never trusted: it is parsed, statically validated, sandbox-tested and promoted (or not) by Python code only.
