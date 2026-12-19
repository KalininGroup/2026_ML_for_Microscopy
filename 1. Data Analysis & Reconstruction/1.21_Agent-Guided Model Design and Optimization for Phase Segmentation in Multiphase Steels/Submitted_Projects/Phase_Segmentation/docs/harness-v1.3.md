# Harness v1.3: what the v1.2 runs showed, and what changed

> Corrected 18 Dec (harness v3 plan, H3): the literature row and the reason under "Not changed". Recounted from `harness/registry/runs/*/literature/`: 13 of the 19 tries with literature used all 4 calls (the plan's 12 counts searches plus full-text reads; the abstract-only read in hub-B3 try 4 also used one of the 4 calls). The 4 calls per try stay by team decision.

**Status:** proposal on `feat/t5-t7-harness-v1-3` (T5, T7), 18 Dec. Configuration change only (minor step): skills, the briefing and the state text the roles read. The loop, roles, judge and keep rule are unchanged, and so are the team decisions (menu, 4 tries, 8 min, 4 literature calls).

## What the 20 agent tries of v1.2 show (`harness/registry/runs/`)

| Finding | Evidence |
|---|---|
| Every try changed exactly one setting | 20 of 20 agent tries, 5 runs |
| All tracks circled the same 5 ideas | U-Net++, focal+dice, lr 0.001, scale augment, martensite weight 2 |
| Single settings rarely clear the keep threshold (+0.005) | hub B3: 4 tries at +0.0017 to +0.0022, all reverted, track ends at B0 |
| Only one hub gain | hub B2 try 2, focal+dice: 0.8128 (+0.0095), kept |
| Parts of the menu never tried | `encoder`, `postprocess`, `lr=0.0001` in no track; `crop` and `fpn` not on the hub |
| The training time limit was never reasoned about | U-Net++ trained 148 epochs vs B0's ~265; no role saw epoch counts |
| The literature budget was used up in most tries | 13 of 19 tries with literature used all 4 calls (hub 5 of 8, Colab 8 of 11); 1–2 searches per try |

**Why:** `propose.md` asked for "one setting per try", and `critic.md` treated several changes as an attribution problem. That is good science, but with 4 tries and a keep threshold 2.5× the seed noise it can leave a track with nothing kept. The skills never stated this trade-off.

## Changes in v1.3

| File | Change |
|---|---|
| `skills/propose.md` | Size the change to the budget: one setting *or* several settings that each have a reason; no repeat of a reverted change without a new reason; the training time is fixed, not the epochs; look at the whole menu |
| `skills/critic.md` | Attribution: several changes are fine when each has a reason. Noise check also asks whether the predicted gain can pass the keep threshold |
| `skills/analyse.md` | Compare the epochs with the reference before blaming the setting |
| `loop.py` (state text) | Shows the keep threshold, the settings no try has changed, and the epochs of every try (`epochs` also goes into the logbook row and the analyst's numbers) |
| `briefing.md` | B0 trains 263–266 epochs in the 8 minutes; training stops at the time limit |

**Leakage:** no setting value is recommended anywhere. The texts describe how to reason (budget, threshold, training time, coverage); the numbers shown are the agent's own logbook and B0, which every track already had.

## Not changed, and why

- **Literature calls stay at 4 per try:** a team decision, not a finding (13 of 19 tries used all 4). v3.0.0 keeps the 4 calls per try and adds a separate 12-call research phase before try 1.
- **Keep rule and seeds:** team decisions. A proposal outside v1.3: the Colab B0 spread (0.012) shows a single seed can't support a +0.005 decision on noisier platforms.
