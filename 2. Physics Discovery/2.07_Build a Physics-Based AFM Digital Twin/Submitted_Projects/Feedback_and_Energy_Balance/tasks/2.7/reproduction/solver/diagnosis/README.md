# Diagnosis tests (both FAILED)

**Simulation only. These two tests failed their written pass rules. They are kept as a record, not as a result to rely on.**

| | One scan (rounds 1) | One extra scan (round 2, item 6) |
|---|---|---|
| Question | name the hidden cause from trace, retrace and error channel | the same, plus a second scan at speed x0.5 and gain x0.7; answers may be "cannot tell" |
| Rule | `PLAN.md`, frozen with hashes in `FROZEN.md` before any unseen case | `PLAN3.md`, `FROZEN3.md` |
| Unseen cases | 240 (new surfaces, noise x2.5, new cantilevers) | 180 (two surface types never used) |
| Result | diagnosis 68.8 % (needed 80); nothing wrong left alone 30 % (needed 90); other four rules passed | acceptable answers 76.1 % (85); nothing wrong not blamed 43 % (90); probe over force limit 6.1 % (5); height error vs the idealised hand rule not shown better; one rule passed (extra scan adds 12.8 points) |
| Stored verdicts | `results/unseen_eval.json`, `results/posthoc.json`, `REPORT.md` | `results/active_eval.json`, `REPORT2.md` (section "Item 6") |

Why: quiet scans of new surfaces were read as faults, and one scan cannot tell a blunt tip from a round surface. With the true cause, the same one-line advice would have cut height error (mean log ratio -1.03 against doing nothing), so the advice menu works and the diagnosis does not.

`src/` and `active/` hold the exact code that was run; `FROZEN*.md` list the SHA-256 of that code and of the development tables. The case tables (54 MB) are not stored; regenerating them with `src/run_table.py` and `active/gen.py` takes about 45 and 25 minutes. The code expects the original folder layout and the compiled round-1 kernel (`../afm_twin/c/contact_kernel.c`), so it is a record of what ran, not part of `reproduce.py`. `REPORT.md` and `REPORT2.md` are the original reports (they contain a few folder names of the working copy; their numbers match the stored JSON).

**Code version note (17 Dec):** both diagnosis verdicts were produced with the twin as it was before the fixes made after an independent review (tapping Kp unit, delay one step too long, noise, engagement; see `../README.md`). They were not rerun and stay as they were. The diagnosis tests used the contact kernel only (delay fix) and, for the two-scan test, the same contact kernel.
