# Packet replay with the v3 texts (plan Task 15, Step 3)

The 8 packets here show the same 8 moments as `../packets/` (hub-B2 and hub-B3, tries 1 to 4), rebuilt with the v3 briefing, skills, state text and card schema. The past runs, scores, analyses and literature calls are the same as before. The blind subagents' answers go next to them as `hub-<track>-try<n>.card.md` (not written yet).

## Pass criterion (copied word for word from the plan, written before the run)

"Pass criterion, written before the run: at least 3 of 8 cards differ from the v1.2 blind card, and at least one card cites a method paper outside the 4 papers v1.2 kept rereading. If not, report and stop before the GPU run."

The 4 papers v1.2 kept rereading (`../../v1.2-analysis.md`, section 3, H1):

| id | title |
|---|---|
| W4392600809 | A Deep Learning Approach to Semantic Segmentation of Steel Microstructures (2024) |
| W4388858758 | Complex-Phase Steel Microstructure Segmentation Using UNet: Analysis across Different Magnifications and Steel Types (2023) |
| W3156693589 | A deep learning approach for complex microstructure inference (2021) |
| W3162292071 | A generic high-throughput microstructure classification and quantification method for regular SEM images of complex steel microstructures combining EBSD labeling and deep learning (2021) |

The v1.2 blind cards to compare with are in `../blind/` under the same file names. Count the card each agent would run first (`run_first`).

## How the packets were built

A script outside the repo (`build_v3_packets.py` in the session scratchpad) does the following for each track T and try N:

1. It reads the v1.2 hub registry (`harness/registry/runs/hub-T/`): the logbook rows of runs 1 to N-1, each with epochs and the training curve parsed from its `train_runs/<run_id>/train.log` by `mh3.agent.training_facts.training_curve`.
2. It fills a fresh `TrackMemory` with only what the track itself wrote before run N. That means its searches and reads (`literature/T.jsonl`), the quotes code accepted (`literature/T_evidence.jsonl`, status `accepted` only, with the card's `expect` as the claim), the analyst's answer on each finished run (`analysis` of the row) and code's decision on each run.
3. It builds an `AgentLoopV2` with these rows and this memory, and with a stand-in literature session that only reports 4 calls left. It then takes:
   - the system prompt: `docs/briefing/briefing.md` (with the menu facts section) plus the main role's `always` skills from `skills/manifest.json`, joined the way `_agent` joins them;
   - the state: `_state()`;
   - the on-demand skills due after run N-1: `_due_skill_text()` (`skills_wiring.due_skills`).
4. It adds the v3 card schema: `SettingChange`, `EvidenceItem`, `HypothesisCard` and `CardSet` from the Task 9 and 10 `card.py`.
5. It ends with the replay instruction: no tools, literature only as the notes in the packet, return a CardSet with 2 or 3 cards as JSON, the card to run first with one line of why, and up to 3 kinds of paper the agent would ask the researcher for.

On-demand skills per packet: B2 t1 none, t2 read-error-map, t3 read-error-map and stuck, t4 read-error-map and last-try. B3 t1 none, t2 and t3 read-error-map, t4 read-error-map and last-try.

Leakage check (done): no packet holds the IoU, run id or hypothesis of its own run or of a later one, or text from the analysis documents. The only hit was 0.8033 in hub-B2 t1, which is the B0 mean in the briefing.

## What differs from the v1.2 packets

- The v3 briefing, with the menu facts section, replaces the v1.2 briefing. The v3 skills `propose`, `research` and `read-figure` replace the v1.2 propose and research skills.
- The state is in the v3 format. It shows every past run with epochs and the training loss at 25, 50, 75 % and the end, the literature calls left and the on-demand skills that apply. It also has the memory block: searches already sent, papers already read, accepted quotes, all analyses so far (v1.2 showed only the last one), and decisions. The memory block keeps the v3 limit of 6000 characters, so older notes come shortened, as they would in a v3 run.
- The card is the v3 card (`expected_iou_gain`, `interactions`, `outside_menu`). The agent returns 2 or 3 cards in a `CardSet`, not one card.
- The v1.2 prompt ended with "submit it with submit_card". Here the end is the replay instruction.

## What these packets cannot show

- **No research phase.** v1.2 had none, so no research brief is in memory. A v3 track would have one before try 1.
- **No tools.** The plan gives the blind subagents the literature tool. In this replay they have no tools, as the orchestrator decided. Papers they name from their own knowledge are counted for the second half of the criterion.
- **Old analyst output.** The analyses are the v1.2 analyst's own words, and their `next_question` sometimes names a setting. The v3 analyst would not name one. They stay as written because the track produced them.
- **No reviews in memory.** The v3 loop of this branch writes no critiques to memory, so none are here.
- **One snapshot per try.** v3 keeps one main session per track. Each packet is a fresh snapshot of the state before run N, not the running session.
- **No model-choice skill for B3.** The `b3_only` skill `model-choice` is not wired into the main role on this branch (Task 12). It is about choosing models, not cards.
