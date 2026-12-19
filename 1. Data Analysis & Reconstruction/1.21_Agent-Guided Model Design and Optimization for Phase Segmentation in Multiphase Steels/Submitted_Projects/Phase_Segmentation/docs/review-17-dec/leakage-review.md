# T7 leakage review of the agent texts (17 Dec, 13:45)

**Scope:** the texts the agents read on branch `exp/t5-method` (draft pull request 50, commit `27d829f`): the four skills in `src/mh3/agent/skills/`, `docs/briefing/briefing.md`, and the prompt strings in `src/mh3/agent/loop.py`.

**Question:** do the texts only say how to reason, or do they say what works?

**Method:** two independent static reads, one by Claude and one by Astra (GPT-6.3, high effort, read only), then compared. Nothing was run.

## Verdict

**No direct leak.** No text names a better menu value, a direction a score will move, a result of our own runs beyond B0, or content of the hidden dataset paper. Both reviewers agree on this.

Four indirect nudges were found. All four reach B2 and B3 in the same way, so they do not bias B2 against B3. They matter only for claims of the kind "the agent found this by itself".

| File | Claude | Astra | Agreed |
|---|---|---|---|
| `propose.md` | clean | clean | clean |
| `research.md` | clean | clean | clean |
| `critic.md` | clean | clean | clean |
| `analyse.md` | acceptable | minor | minor, keep |
| `briefing.md` | minor | minor | minor, one fix proposed |
| `loop.py` prompts | minor | minor | minor, for Andrei to decide |

## The four nudges

1. **`briefing.md:17` names Zenodo record 11224127.** The record id is a lookup key for the hidden dataset paper. The literature tool blocks that paper under every id and by title, and the agents have no other web access, so the risk is small. *Proposed fix:* drop the record number from the agent's copy of the briefing and keep the licence. Cheap and safe.
2. **`loop.py:93, 269-270` shows the agent five reference scores:** martensite IoU, fraction error, martensite recall, boundary error rate, small regions missed. Recall appears without precision, and missed regions without false regions. Found by Astra. This points attention at under-segmentation and fine detail. *Options:* show only the two keep-rule scores, or show the full set. Changing it now would make new runs differ from runs already done, so it is a decision for Andrei.
3. **`briefing.md:23` gives the class balance** (72% ferrite, 28% martensite, 7% to 64% per field). Astra reads this as a hint toward `martensite_weight`. Claude disagrees on the weight: it is a plain fact about the training data that any researcher computes first, and it does not say that weighting helps. *Agreed:* keep it, and name it in the summary as information the agents were given.
4. **`analyse.md:8` lists where to look for errors** (boundaries, small regions, fields with much or little of a phase). Astra reads it as priming. Claude reads it as a description of the checks the code already computes. *Agreed:* keep it, it names no setting.

## The three text edits of pull request 50

`research.md` items 5 and 6, `propose.md` item 7 and `critic.md` item 4 only say how to quote, how to mark a passage as for or against, and what the critic checks. They name no menu value, material result or paper. Both reviewers: clean.

## Not checked

- The prompts as they are at run time, with a filled logbook.
- Tool descriptions, schema field descriptions and validation error texts outside the six files.
- That B2 and B3 logbooks stay apart at run time.
- Where the class balance numbers came from. They match the output of `prepare_data.py` (71.43% and 28.14%), so they were computed from the data, but the briefing text itself was not traced.
- Nick's 26 skill texts in pull request 46. They are not loaded by the loop.

## For the summary

A fair one-line statement: "The agents received the task, the data facts, the settings menu, the B0 configuration and scores, and five reference diagnostics. An independent two-model review found no text that states which setting works."
