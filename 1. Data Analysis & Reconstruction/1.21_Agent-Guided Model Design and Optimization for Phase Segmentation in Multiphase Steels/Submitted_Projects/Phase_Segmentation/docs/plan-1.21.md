# Challenge 1.21: team plan

What we must deliver, the tasks that get us there, and who owns each. **Live status is on GitHub:** [board](https://github.com/users/andreisticlaru/projects/1) and [tracker issue #29](https://github.com/andreisticlaru/microscopy-hackathon-3/issues/29). How that works: [tracking.md](tracking.md).

**How to read this plan**

- **Rules** are only the official requirements (section 2) and the official schedule (section 8).
- **Team decisions** are marked as such in section 3.
- **Everything else is a proposal.** Items marked *(super-plan proposal)* come from our old, deleted AI-generated plan; they are ideas, not agreements.
- **Each owner decides how to build their task** and writes their own sub-plan, on their branch. Keep it chill and open.

**The only hard deadline:** submission, **Fri 18 Dec 05:59 Vienna** (23:59 EST). The organisers advise submitting on Thursday evening. Local presentations are Thu 15:00–18:00.

## 1. The challenge in one paragraph

We don't just build the best steel segmentation model. We build an **agent that does an ML researcher's job**: read the data, search the literature, design, train, analyse errors, improve. Then we **compare it with researcher-led development** on the DP800 ferrite–martensite SEM benchmark: B0 baseline, B1 researcher-led, B2 agent with one LLM, B3 agent that picks the LLM per task. We report accuracy, phase-fraction error, researcher effort, execution time and LLM resource use. The trap is **leakage** (see [framing-1.21.md](framing-1.21.md)): if we give the agent our own answers, we measure ourselves, not the agent.

Sources: the official [proposal](../topic/github/proposal.md), the [Miro challenge text](../topic/miro/README.md), and our [framing Q&A](framing-1.21.md).

## 2. Requirements (official)

R1–R16 come from the proposal and the Miro text; R17–R20 from the hackathon and the TU Wien local node.

| ID | Requirement |
|---|---|
| **R1** | **Agentic system:** a main agent coordinates priorities and LLM selection. A replaceable CNN research module designs, runs and evaluates segmentation experiments. |
| **R2** | **Tools:** literature search and full-text access, image and mask inspection, training and inference, numerical evaluation, visualisation, task-dependent LLM calls. |
| **R3** | **Data:** 170 prepared DP800 image–mask pairs, **split 143 train / 20 validation / 7 internal test**. Labels 0 ferrite, 1 martensite, 255 ignored; 255 is excluded from losses and evaluation. Audit original-field identities and derived crops for leakage. Keep source attribution (Zenodo 11224127, CC BY 4.0) and preprocessing records. |
| **R4** | **Selection and test:** training fits weights, validation guides designs and selects the final configuration, test evaluates it **without using test results for further tuning**. Record prior test exposure. |
| **R5** | **B0:** a common initial model, training configuration and reference result shared by all conditions. |
| **R6** | **B1, researcher-led:** the researcher reviews literature, chooses architectures and hyperparameters, runs code, interprets results and selects the next experiment **without a research agent**. B1 may also investigate new architectures and methods. |
| **R7** | **B2, single-LLM agent:** literature-guided design, execution, validation and improvement, using one LLM for language-model tasks. |
| **R8** | **B3, task-dependent LLMs:** same workflow and tools as B2, but the main agent selects or changes LLMs by task requirements, observed response quality, failure history, latency and resource use. Log the model, selection rationale, calls, tokens and time. |
| **R9** | **Comparable conditions:** same data split, B0 information, evaluation rules, compute conditions and literature access. Each condition keeps its own experimental history. Compare at comparable resource-use levels; record actual compute and elapsed time. |
| **R10** | **Literature-linked decisions:** record what was actually read; link each decision to its references, applicability and testable expectation. Record the references and methods selected in each condition. |
| **R11** | **Segmentation metrics:** per-phase IoU, mean IoU, precision and recall; ferrite and martensite reported separately. Inspect missed small regions, false positives and boundary errors. |
| **R12** | **Phase-fraction metrics:** signed error and mean absolute error of image-level phase-area fractions, in percentage points, including martensite fraction error. |
| **R13** | **Visual error analysis:** the same field as SEM input, ground truth, B0 prediction, improved prediction and error map; relate score changes to actual microstructural features. |
| **R14** | **Research efficiency:** researcher time and interventions, training and total runtime, LLM calls, tokens, latency, retries and measurable cost. **Setup effort recorded separately** from recurring work. |
| **R15** | **Experiment log and reporting:** an experiment log connecting references, hypotheses, validation results and decisions. Keep unsuccessful experiments. Report the best observed configuration, no global-optimum claim. Report segmentation performance and automation efficiency separately; include limitations and cost–quality tradeoffs. |
| **R16** | **Reproducibility:** selected architecture, settings, code and trained weights; split identities, random seeds and software configurations recorded. |
| **R17** | **Video:** about 2 minutes. |
| **R18** | **Summary:** 2 pages. |
| **R19** | **Code:** a link to our code (GitHub). All data, code and results must be fully open. |
| **R20** | **Local final presentation** (needed for a TISS grade): the team picks one 10-minute slot, Thu 15:00–18:00, and presents for 2–3 minutes; the rest is questions and feedback. |

## 3. Team decisions and open proposals

| Topic | Status | What |
|---|---|---|
| LLM calls | **Team decision** | **LangChain for every LLM call**, so any LLM can be plugged in (needed for B3). |
| Where the agent runs | **Team decision** | **On the TU Wien JupyterHub (V100)**, next to the GPU. |
| GPU use | **Team decision** | **One GPU job at a time**, for clean GPU-time numbers. |
| Same information for every track | Official (R9) | Same split, B0 information, evaluation rules, compute and literature access. How we package it (e.g. a shared briefing) is open. |
| Setup effort | Official (R14) | Record setup work separately. How (e.g. an hours log) is up to T9. |
| Budget per track | Proposal | Comparable resources are official (R9); the number is open. *(super-plan proposal: 6 runs of ~10 GPU min; David's minimum: 2 per track)* |
| Fixed settings menu for the agent | Proposal, open | *(super-plan proposal)* The agent picks from a fixed list of settings instead of writing code. Cheaper and easier to compare, but the proposal says the architecture "is not restricted". If we do it, it's a stated limitation. |
| B1 and the run tool | Open | B1 may use our run tool, but officially it may also investigate new architectures and methods (R6). |
| Keep-or-revert rule | Proposal, open | *(super-plan proposal)* A shared rule for keeping a change. Officially only: validation selects the final configuration (R4). |
| B1 and LLM use | Open | The proposal only says "without a research agent". |

## 4. What already exists

- **Data:** the organisers' prepared 143/20/7 subset is **not public yet**. Daniel built a stand-in split on the hub from the original Zenodo archive, with the official sizes (PR #12). How he built it is his choice, not an official definition; the organiser question in section 9 covers it.
- **Scoring:** stand-ins for scores and error maps in `src/mh3/_stubs.py` (PR #12), without tests.
- **Training toolset (T3):** Daniel, PR #12, open.
- **B0 (T4):** Daniel, 3 seeds on the V100, PR #13, open. Martensite IoU **0.800 ± 0.003**, ferrite IoU 0.922, mIoU 0.861, martensite fraction MAE **1.29 ± 0.10 pp**, on the stand-in split.
- **Agent loop (T5):** David's starting point (PR #5).
- **Video material (T14):** David's draft video, narration and pictures (PR #4).
- Nothing else is pushed yet (checked Wed 16 Dec, 21:45).

## 5. Progress overview

Snapshot of Wed 16 Dec 21:45. **The live status is on the [board](https://github.com/users/andreisticlaru/projects/1).**

| Task | Owner | Status | Issue |
|---|---|---|---|
| T1 Data + split | Andrei & Daniel | 🟡 stand-in on hub, not in repo | #15 |
| T2 Scoring + error maps | Andrei | 🟡 stand-in, no tests | #16 |
| T3 Training toolset | Daniel | 🟡 PR #12 open | #17 |
| T4 B0 baseline | Daniel | 🟡 PR #13 open | #18 |
| T5 Agent loop | Andrei & David | 🟡 starting point (PR #5) | #19 |
| T6 Literature tool | Nick | ⬜ | #20 |
| T7 Agent context + leakage review | David, Nick, Daniel | ⬜ | #21 |
| T8 B3 model selection | Andrei | ⬜ | #22 |
| T9 Logs, rules, organiser | Nick | ⬜ | #23 |
| T10 B1 researcher-led track | Daniel | ⬜ (open) | #24 |
| T11 Agent runs B2 + B3 | David & Andrei | ⬜ | #25 |
| T12 Final test, table, figures | Andrei | ⬜ | #26 |
| T13 Weights and demo | Daniel | ⬜ | #27 |
| T14 Video, summary, talk | David (video), Nick (summary, talk) | ⬜ | #28 |

## 6. Tasks

Each task: owner, requirements it covers, goal, dependencies. **A task is done when its PR is merged into `dev` and the owner confirms the covered requirements are met** (no-code tasks: the owner moves the card to Done). Ideas for how to do it are proposals; the owner decides.

### T1 · Data and split · Andrei & Daniel · R3, R4, R16
**Goal:** the data and the 143/20/7 split are reproducible from the repo, with source attribution, preprocessing records and a leakage audit (fields, crops). Starts from Daniel's stand-in on the hub; switches to the organisers' subset if it arrives.
**Depends on:** nothing.

### T2 · Scoring and error maps · Andrei · R11, R12, R13
**Goal:** one scoring module every track uses, with the official metrics (per-phase IoU, mIoU, precision, recall, signed and absolute fraction error) and error maps; 255 excluded. Starts from Daniel's stand-ins.
**Depends on:** T1.

### T3 · Training toolset · Daniel · R2, R9, R16
**Goal:** training and inference code shared by the tracks. Code exists (PR #12); done when merged.

### T4 · B0 baseline · Daniel · R5, R9
**Goal:** the common B0 result. Runs exist (PR #13); done when merged. If T1 or T2 change the data or the metrics, B0 may need a re-run.

### T5 · Agent loop · Andrei & David · R1, R7, R14, R15
**Goal:** the agentic system: a main agent plus a research module that does literature-guided design, execution, validation and improvement by itself, and logs every experiment (also failed ones) with references, hypothesis, result and decision, plus LLM usage. LLM calls through LangChain (team decision). Starts from PR #5; how is up to the owners.
**Depends on:** T3; T6 and T7 for real runs.

### T6 · Literature tool · Nick · R2, R10, R9
**Goal:** the agent can search the literature and read what's accessible by itself, and what it actually read is recorded. **It must work as a tool of a LangChain agent.** Same literature access for every track, and no pre-picked papers (leakage).
**Depends on:** nothing.

### T7 · Agent context and leakage review · David, Nick & Daniel · R9, R6, R7
**Goal:** every track starts from the same B0 information, and the agent's context contains no answers (leakage).
*(super-plan proposal, the owners decide)*: a shared task card (Nick & Daniel), a general how-to-work context for the agent (David), and a leakage review of both (Nick), e.g. "does it say what works for this steel, name papers, or contain our own results beyond B0?".
**Depends on:** T4.

### T8 · B3 model selection · Andrei · R8, R14
**Goal:** in B3 the main agent selects or changes LLMs by task requirements, response quality, failure history, latency and resource use, and logs model, rationale, calls, tokens and time. B2 uses one LLM through the same workflow. How is up to the owner.
**Depends on:** T5.

### T9 · Logs, rules, organiser contact · Nick · R14, R4, R15
- [ ] Send the organiser questions (section 9) to Heeju Ahn and post them on Slack.
- [ ] Set up a way to record setup effort (e.g. an hours log) and tell everyone.
- [ ] Add the experiment rules the team agrees on to CLAUDE.md.
- [ ] Create the summary skeleton.

### T10 · B1 researcher-led track · Daniel · R6, R10, R14 · ⚠ open
**What's required:** a researcher, without a research agent, reviews literature, chooses architectures and settings, runs code, interprets results and selects the next experiment, under the same conditions (R9), recording time and references.
**One lightweight option:** Daniel does a few experiments, writes down hypothesis and sources before each, and logs his time.
**Open:** whether and how much B1 we do (organiser question 3).
**Depends on:** T4, T7.

### T11 · Agent runs (B2, B3) · David & Andrei · R7, R8, R9, R14
**Goal:** B2 and B3 run on the hub with the real tools, under comparable resources, with LLM usage and cost logged. Timing is up to the owners. API key never in the repo.
**Depends on:** T5, T6, T7, T8.

### T12 · Final test, results table, figures · Andrei · R4, R11, R12, R13, R14, R15
**Goal:** select each track's final configuration on validation and evaluate it on the 7 test images without further tuning (record test exposure). Build the comparison of all tracks on the official measures, the side-by-side error-map figure, and the cost–quality tradeoff.
**Depends on:** T4, T10, T11.

### T13 · Weights and demo · Daniel · R16, R19
**Goal:** the selected architecture, settings, code and trained weights are available, so others can reproduce the result. A demo notebook is a nice-to-have; where it runs is open.
**Depends on:** T4, later the selected weights.

### T14 · Video, summary, talk · David (video), Nick (summary, talk) · R17, R18, R19, R20
- [ ] Video, about 2 minutes (David).
- [ ] 2-page summary (Nick), including limitations and cost–quality tradeoffs.
- [ ] Local presentation: pick a 10-minute slot, 2–3 minutes talk (Nick).
- [ ] Submitted before Fri 05:59 Vienna (advised: Thursday evening): video, summary, GitHub link.

### Ideas if there's time *(super-plan proposals)*
- A live view of the agent's log, for the video.
- B2 without the literature tool, to see whether literature helps.

## 7. Coverage: requirement → tasks

| Req | Covered by |
|---|---|
| R1 agentic system | T5 |
| R2 tools | T3, T6, T2 |
| R3 data + split | T1 |
| R4 selection and test | T1, T9, T12 |
| R5 B0 | T4 |
| R6 B1 | T10, T7 |
| R7 B2 | T5, T7, T11 |
| R8 B3 | T8, T11 |
| R9 comparable conditions | T3, T4, T6, T7, T11 |
| R10 literature-linked decisions | T6, T10 |
| R11 segmentation metrics | T2, T12 |
| R12 phase-fraction metrics | T2, T12 |
| R13 visual error analysis | T2, T12 |
| R14 efficiency + setup effort | T5, T8, T9, T10, T11, T12 |
| R15 experiment log + reporting | T5, T9, T12 |
| R16 reproducibility | T1, T3, T13 |
| R17 video | T14 |
| R18 summary | T14 |
| R19 open code | T13, T14 |
| R20 local presentation | T14 |

## 8. Dependencies and official schedule

```mermaid
flowchart TD
    T1["T1 Data + split<br/>Andrei & Daniel"] --> T2["T2 Scoring<br/>Andrei"]
    T3["T3 Training toolset<br/>Daniel"] --> T4["T4 B0 baseline<br/>Daniel"]
    T2 -.->|"may re-check B0"| T4
    T4 --> T7["T7 Agent context + leakage review<br/>David, Nick, Daniel"]
    T3 --> T5["T5 Agent loop<br/>Andrei & David"]
    T6["T6 Literature tool<br/>Nick"] --> T11
    T5 --> T8["T8 B3 model selection<br/>Andrei"]
    T5 --> T11["T11 Agent runs B2 + B3<br/>David & Andrei"]
    T7 --> T11
    T8 --> T11
    T7 --> T10["T10 B1 researcher-led<br/>Daniel"]
    T9["T9 Logs, rules, organiser<br/>Nick"] --> T12
    T10 --> T12["T12 Final test + figures<br/>Andrei"]
    T11 --> T12
    T4 --> T13["T13 Weights and demo<br/>Daniel"]
    T12 --> T14["T14 Video, summary, talk<br/>David, Nick"]
    T13 --> T14
```

Official times only (TU Wien local node and the international deadline). When each task happens is up to its owner.

```mermaid
gantt
    title Official schedule, Thu 17 to Fri 18 Dec (Vienna)
    dateFormat YYYY-MM-DD HH:mm
    axisFormat %a %H:%M
    section Local node
    Local node open (Fachgruppenraum Physik) :n1, 2026-12-17 09:00, 2026-12-17 21:00
    Local final presentations (10-min slots) :crit, p1, 2026-12-17 15:00, 2026-12-17 18:00
    section Submission
    Advised submission window (Thursday evening) :s1, 2026-12-17 18:00, 2026-12-18 00:00
    Submission deadline :milestone, m1, 2026-12-18 05:59, 0m
```

## 9. Open decisions and questions

**For the organiser (Heeju Ahn; Nick sends, T9):**
1. Where is the prepared 143/20/7 subset? Until it arrives we use a stand-in split with the same sizes. Is that acceptable?
2. Is there a reference B0 configuration we should use?
3. **Is B1 required, and in what form?** Is a small researcher-led track by one team member enough?
4. How should researcher effort be measured (time, interventions, both)?
5. Is a fixed list of settings for the agent acceptable, given that the architecture "is not restricted"?

**For the team:**
- [ ] B1: whether and how much.
- [ ] Budget per track (same for every track).
- [ ] Fixed settings menu for the agent: yes or no.
- [ ] A shared keep-or-revert rule: yes or no.
- [ ] B1 and LLM use.
- [ ] Hub account and API key for the agent runs (the key never goes in the repo).
- [ ] B3 model pool: Claude models only, or other providers too.
