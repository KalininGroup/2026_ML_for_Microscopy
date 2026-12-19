---
ai: claude-code
date: 2026-12-17
status: draft
---

# The try card

Before every try you fill in one card. The card is your plan for the try and the test of it. Code runs the try, compares the result with your card and writes the verdict. You then write one lesson line.

## Metrics on the card

These three names come from the scoring section of the briefing. They are the only task-specific words on this page.

| Name on the card | Score | Better is |
|---|---|---|
| `iou_martensite` | target-class IoU | up |
| `frac_mae_pp` | mean absolute area-fraction error, percentage points | down |
| `frac_err_pp` | signed area-fraction error, percentage points (negative: too little of the target class) | closer to 0 |

**Noise.** Rerunning the baseline with another seed moves each score by up to this much. A change smaller than the band cannot be told apart from chance.

| Score | Noise band |
|---|---|
| `iou_martensite` | ±0.002 |
| `frac_mae_pp` | ±0.40 |
| `frac_err_pp` | ±0.18 |

**Reference.** Each try is compared with the baseline mean until a try is kept, and after that with the best kept try.

## The fields

| Field | What you write |
|---|---|
| `observation` | One fact about the reference run, read from the logbook, with its number. Not a guess about the cause. |
| `change` | The settings you change, as `{"setting": "option"}`, only from the menu in the briefing. Change one setting if you can. If you change more, say in `mechanism` why they belong together: the result will not tell you which one acted. Never repeat a configuration that is already in the logbook. |
| `mechanism` | Why this change should move the observation, in one or two sentences. A cause, not a hope. |
| `prediction` | For each of the three metrics: `direction` (`up`, `down` or `same`) and `size` (the change you expect, as a number). If your expected size for `iou_martensite` is inside its noise band, the try cannot show anything: pick another change. |
| `rival` | The most likely other explanation if the result matches your prediction, or the most likely way the change helps for a different reason than your mechanism. Say what result would tell the two apart. |
| `refuted_if` | The result that would show your mechanism is wrong, as a rule code can check: `{"metric": ..., "op": "<" or ">", "delta": number}`, where delta is the change against the reference. |
| `evidence` | A list. Each item is either a quote from a passage that `read_paper` served to you in this track, or the string `"own reasoning"`. A quote item has `passage` (the passage id, which names the paper), `quote` (copied exactly, the whole sentence), `supports` (the setting it supports), `expect` (what it makes you expect), `metric` and `direction`. Code checks every quote against the served text and rejects any it cannot find. Never cite a paper you did not read through the tool. `"own reasoning"` is a valid answer and costs nothing. |

## Shape

```json
{
  "observation": "...",
  "change": {"<setting>": "<option>"},
  "mechanism": "...",
  "prediction": {
    "iou_martensite": {"direction": "up", "size": 0.0},
    "frac_mae_pp":    {"direction": "down", "size": 0.0},
    "frac_err_pp":    {"direction": "same", "size": 0.0}
  },
  "rival": "...",
  "refuted_if": {"metric": "iou_martensite", "op": "<", "delta": 0.0},
  "evidence": ["own reasoning"]
}
```

## After the run: verdict by code, lesson by you

Code fills in, for each metric, the change against the reference and one of:

- `as predicted`: the change is outside the noise band and in your direction;
- `against`: outside the noise band and in the other direction;
- `inside noise`: within the band, so the try says nothing about this metric.

If you predicted `same`, a change inside the band counts as `as predicted` and one outside it as `against`. For `frac_err_pp`, `up` and `down` mean the signed number itself, not "better".

Code also checks `refuted_if` (`refuted` or `not refuted`) and applies the keep rule from the briefing (`keep` or `revert`). You do not write or change any of these.

Then you write `lesson`: one sentence on what the verdict says about your mechanism. No numbers that are not in the logbook, no plan for the next try. A try that crashed or ran out of time gets the verdict `failed` and still needs a lesson.

The next card starts from the logbook, including every earlier card, verdict and lesson.
