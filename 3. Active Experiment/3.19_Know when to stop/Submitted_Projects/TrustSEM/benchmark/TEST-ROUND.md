# Test round with the big prompt: how to work
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers and rules are unchanged.

Attachments: `CHALLENGE-3.19.md` (complete official challenge), `BIG-PROMPT.md` (data, what has already been tried and the question) and this file.
Your name and your angle are in the message. Here you do not just give an opinion: **read, write your code, run it and report**.

These instructions prevail over `CONTEXT.md` and `AGENTS.md` wherever they differ.

## Steps
1. Read `benchmark/candidates/claude_code_r2.py` (baseline method) and `benchmark/candidates/PLANTILLA.py` (interface).
2. BEFORE running anything, write in `borradores/r3_<nombre>/NOTAS.md`, for each mission: formula, sign, parameters,
   view (`bse_low` or `bse_high`), why it makes physical sense and what result would refute it.
3. Run 1 = Measure mission (`medir.py`). Run 2 = Doubt mission (`dudar.py`: the baseline changing only `risk`).
   **Those two are the ones that count.** Up to 3 more runs ONLY to fix code errors, never to retouch
   after seeing the result. Record all of them. Maximum 5 in total.
4. The bench prints error, P2, P5, the 6 Spearman risk-error values and how much the predictions move (spread and
   correlation). P5 is exploratory: no result confirms anything.
5. Complete `NOTAS.md` (maximum 30 lines): p, effect size in pp, table per region, in which specimen it fails and why
   you think so, verified / inferred / unknown.

## Rules
- Write only in `borradores/r3_<nombre>/`. Do not read `HELD-OUT-RESULTS.md` or `externo*` folders: they no longer decide anything.
- Nothing is tuned with the test specimen.
- Everything is run inside a CLOSED SANDBOX (no internet, without your personal folder, 4 threads, 3.5 GB, 15 min).
  Any other command is rejected and your session ends; do not chain. Set a time limit of 900000 ms in the terminal tool.
```
mkdir -p borradores/r3_<nombre>
benchmark/sandbox.sh r3_<nombre> borradores/r3_<nombre>/analisis.py
benchmark/sandbox.sh r3_<nombre> banco borradores/r3_<nombre>/medir.py
```
  The first form runs whatever Python you want (numpy, scipy, scikit-learn) but WITHOUT masks: use it to look at images,
  try features or debug. The second is the internal bench and is the only one that counts as a run. Print little.
To read files use the read tool. NEVER use `sed`, `awk`, chained `cat`, `;`, `|` or `&&`: they are rejected and you lose the session. Another view is requested with `replay.request("bse_high")`, training it in `fit`.
