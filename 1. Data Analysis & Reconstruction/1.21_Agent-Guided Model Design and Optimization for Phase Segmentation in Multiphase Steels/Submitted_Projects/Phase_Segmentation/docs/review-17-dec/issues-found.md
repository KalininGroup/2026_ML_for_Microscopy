# Issues we found in our own agent, and what we did about them

Challenge 1.21, Group 6. Status: 17 Dec 2026, 15:00.

We tested the agent before trusting its results. This page lists what the tests flagged, how we know, and what changed. All fixes are in draft pull request 50 (branch `exp/t5-method`) unless noted.

## The short version

The agent read papers but almost never cited them: 0 of 4 tries in the first test runs. The cause was in our code and in our instructions, not in the AI model. After the fix, 6 of 12 real tries cite a verified passage (5 of 8 in the first B2 and B3 runs, 1 of 4 in a second B2 run), and several of those passages argue against the agent's own idea.

## Fixed

| # | What was flagged | How we know | What we changed | Commit |
|---|---|---|---|---|
| 1 | **The revise round forgot the evidence.** When the critic said "revise", the agent started a fresh conversation with only the critic's complaints. Its first card and the researcher's findings were gone. | In 5 of 5 dry-run cases the agent resubmitted with empty evidence. | The revise round now also gets the previous card and the researcher's replies. | `ab4934d` |
| 2 | **The instructions only asked for supporting passages.** A passage against an idea had no place to go, and "own reasoning" was the easy way out. | 0 of 4 tries cited a paper, on both tracks. | The researcher returns exact sentences for and against. Every passage that shaped the choice goes into evidence. The critic flags a paper named without an evidence item. No steel knowledge was added. | `6d25b0a` |
| 3 | **Quotes were scored against the wrong result.** After training, a quote was marked right or wrong even when it was about a setting the try did not change. | Code reading and a failing test. | Only quotes about a changed setting get an outcome. | `a1f11da` |
| 4 | **Old citations were scored again.** The outcome step scored every citation of the session, not only those of the card that ran. | Code reading and a test. | It scores only the run card's citations. | `73564da` |
| 5 | **Rejected cards were lost.** Only the last proposal round's rejected cards reached the logbook. | Code reading. | Rejected cards from every round are kept. | `f942426` |
| 6 | **No record of what each AI role said.** Problems 1 and 2 were hard to see from the logbook alone. | We could not explain the missing citations at first. | One trace file per run. | `b9def21` |
| 7 | **The briefing named a tool that does not exist** (`train`) and still held open placeholders. | Reading the briefing as the agent would. | Tool line removed, agreed decisions filled in. Overlaps with pull request 41, which should win at merge. | `27d829f` |

## Found, not a code fault

| # | What was flagged | How we know | What we do now |
|---|---|---|---|
| 8 | **The paper search ran out of daily credits without stopping the run.** OpenAlex gives 10,000 credits per day. Our test runs used them up, and the next real run could not open full papers. | Laptop run: 0 citations, log line "daily credit budget almost used up", 70 of 10,000 credits left. | Check the budget before every run (`python -m mh3.literature budget`). Never share one literature cache between two runs of a track. |

## Still open, stated as limits

| # | Limit | How we know |
|---|---|---|
| 9 | **Quotes are checked for exact wording, not for relevance.** | A second AI graded 20 quotes from the test runs: 10 relevant, 2 weak, 8 stretched. Example: the UNet++ quotes come from medical imaging, not steel. |
| 10 | **One seed per try.** The baseline moves by about ±0.006 between seeds on Colab, so small gains can be chance. | Three baseline seeds: 0.7949, 0.8067, 0.7996. |
| 11 | **The keep rule compares try 1 with a stored baseline score** (0.803 from the hub), not with the baseline trained on the same machine (0.800 on Colab). | Code reading. |
| 12 | **Four small hints in what the agent reads.** No direct leak of the dataset paper, but a Zenodo record number, unevenly chosen reference scores, the class balance and error locations nudge the agent. | Leakage review by two AIs, [leakage-review.md](leakage-review.md). |

## Before and after

| | Before the fix | After the fix |
|---|---|---|
| Dry runs, tries with a verified citation | 0 of 4 (B2 and B3) | 2 to 3 of 4 |
| Real runs on Colab, tries with a citation | not run | B2: 3 of 4. B3: 2 of 4. Second B2 run: 1 of 4 |
| Martensite IoU, baseline 0.800 | | B2: 0.823. B3: 0.815 |
| API cost per track | | B2: 1.75 USD. B3: 1.37 USD |

How it was tested: 22 dry runs with fake training (29.54 USD), then real runs on a Colab L4 GPU. 98 unit tests pass.

Not tested: the fixes 4 and 5 in a real run, and the second agent loop (v2).
