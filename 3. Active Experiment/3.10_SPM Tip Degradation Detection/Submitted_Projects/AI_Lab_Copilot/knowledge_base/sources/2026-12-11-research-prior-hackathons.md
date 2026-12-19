# Source summary: Microscopy Hackathon 3 rules, prizes, and earlier editions

- Origin: web research by a Claude subagent, accessed 2026-12-11. Secondary summary;
  claims are Not verified by us unless stated. Section 3 is the agent's inference.
- Source keys (base `https://kaliningroup.github.io`): [H3] /mic_hackathon_3/, [AW3] .../awards/, [AG3] .../agenda/,
  [QA3] .../organizer-qa/, [FAQ3] .../faq/, [RES3] .../resources/, [DT3] .../digital_twins/, [SITES3] .../sites/,
  [BH3] .../beyond-hackathon/, [H2-AW] /mic_hackathon_2/awards/, [H2-SUB] /mic_hackathon_2/submissions/,
  [H2-SUM] /mic_hackathon_2/summary/, [H1] /mic-hackathon/, [H1-P] /mic-hackathon/projects/, [H1-S] /mic-hackathon/submission
- Not read: Slack/Miro. arXiv:2506.08423 read 2026-12-14: see [2024 paper summary](2026-12-14-mic-hackathon-2024-paper.md) (gives the 2024 rubric).

## 1. This edition (2026)
- Hacking 15-17 Dec; 14 Dec is challenge release / Miro access. Registration listed open until 13 Dec [H3].
- Deadline: Thu 17 Dec 23:59 EST. Deliverables: ~2-minute video, 1-2 page summary (Google Docs preferred), code
  (GitHub or shared folder). "Submission procedure will be updated soon" [AG3].
- Challenges confidential until one day before [QA3, RES3]. Own datasets allowed "with advance notice"; organisers
  asked for two weeks ahead, window likely passed [QA3, FAQ3].
- Rules: everything submitted (data, code, results) must be open; solo teams allowed, no max size stated; code
  assistants explicitly fine [FAQ3]. Published data usable if workflow and results are open-source [QA3]. Whether
  pre-existing code or real instruments are allowed: not addressed.
- Judging: "multi-person panel using a non-disclosed rubric", focus on "domain understanding, physical significance,
  and solution robustness" [QA3]. Some sponsors pick independently [FAQ3]. Announcement ~2-3 weeks after deadline [AG3].
- Prizes [AW3]:

| Sponsor | Award | Amount |
|---|---|---|
| Quantum Design | Overall Winner | $7,000 |
| Quantum Design | "Beyond The Surface" | $3,000 |
| Oxford Instruments - Asylum Research | Best AFM/SPM Project | $4,000 |
| Nanosurf | "Nanosurf Award" | $3,000 |
| Park Systems | Innovation Award | $3,000 |
| Covalent | Covalent Award | $5,000 |
| NTT DATA | TBA | $5,000 |
| Zurich Instruments | Cross-correlative measurements & control | $1,000 |
| Theia Scientific | Outstanding application of AI to microscopy | $1,000 |
| Valency | Best use of Valency MCP | $750 / $500 / $250 |
| Anthropic | Overall winner, runner-up, "best agent-driven instrument project" | API credits |

- Nanosurf Award: no criteria published [AW3]. Nanosurf hosts a site in Liestal; contact copilot@nanosurf.com [SITES3].
- Twins provided: DTMicroscope (SPM + STEM), TEM-view, EDMORE, Virtual SEM. No STM twin [DT3].

## 2. Earlier editions
- 2024: 19 submissions [H1-P]; eight open topics [H1-S]. 1st GANder (image-to-image translation of ferroelectric
  domains); 2nd AutoScriptCopilot (LLM microscope scripting); 3rd image-to-graph structure discovery (AFM);
  honourable mention AFM automation via segmentation [H1]. No judging criteria published.
- 2025: 250+ participants, 70+ projects [H2-SUM]; 68 submissions listed, ~14 AFM/SPM, STM only simulated [H2-SUB].
  Overall: H-051 interpretable digital twin + RL for STEM aberration correction ($7k). 2nd: H-065 latent-space-guided
  autonomous EBSD. Best AFM/SPM (Asylum): H-035 ferroelectric domain-wall morphology. Best interactivity: H-022
  active-learning scanning agent [H2-AW]. Awards "based on judging scores and sponsor selections"; several teams won
  multiple prizes. H-004 "Alexa for AFM" (repo "TeamNanosurf_AFM_STT"): voice control of an AFM via API [H2-SUB].
- Common to winners (inference): closed loop or digital twin tied to instrument control, physically interpretable
  result, working demo. Pure LLM wrappers and tutorials rarely placed high.

## 3. Recommendations (agent inference, proposal only)
1. Closed loop on the real Naio hardware; nearly all past entries used simulated or pre-recorded data, organisers
   promote "run code on real microscopes" [BH3]. One project could target Nanosurf, Asylum AFM/SPM, Park, Anthropic
   agent-instrument and overall prizes.
2. Fill the STM gap: wrap the fast STM simulator as an open digital twin, train on synthetic data, show sim-to-real
   on the Naio STM (HOPG or Au) with physics validation and uncertainty.
3. Use Nanosurf's Python interface; see [Nanosurf Python tooling](2026-12-11-research-nanosurf-python.md).
4. Prepare before 14 Dec: instrument API connection, tip and sample, simulator packaging. Film the real instrument
   responding; the video carries the judging.
5. Valency MCP for literature grounding (free for academics) [RES3].

Avoid: electron-microscopy challenges; generic LLM chat-with-microscope (done 2024, 2025); ML-DFT as centrepiece;
closed-source; over-scoping; simulation-only without experimental validation.

Open questions for Slack: is a self-defined project on our own instrument allowed outside the released challenges;
what does the Nanosurf Award reward.
