# Project overview: HackathonNSF

Updated: 2026-12-15. Sources: [brainstorming notes](sources/2026-12-11-brainstorming.md), [2024 paper](sources/2026-12-14-mic-hackathon-2024-paper.md).

## Goal
Take part in Microscopy Hackathon 3 (https://kaliningroup.github.io/mic_hackathon_3/).
Concrete project topic (2026-12-15): challenge 3.10 (tip degradation) with 1.12 (AFM data quality) fused in, as a
"scan co-pilot" ([ADR-0002](decisions/0002-topic-3-10-main-1-12-side.md),
[overview](plans/2026-12-15-scan-copilot-overview.md); the overview awaits the user's final confirmation).

## Scope
See the [overview](plans/2026-12-15-scan-copilot-overview.md). Earlier candidate direction (proposal from research, not decided): closed loop on the real Naio
AFM/STM plus an open STM digital twin; see [sources](sources/index.md). Open question from the notes: build an AFM digital twin or
use an existing one.

## Constraints
- Team: Tim Seifert, Niclas Tim Przibylla; three PCs with the same hardware, shared work. Machine names since
  2026-12-15: PC Tim (was "PC 1"), PC Nick (was "PC 2"), PC 3.
- Timeline: Mon 2026-12-14 topic presentation; Tue 15 to Thu 17 hackathon;
  Thu 2026-12-17 final presentation.
- Real-instrument use is optional (user, 2026-12-11): keep it in mind, decide during the hackathon.
- Assets: two workstations (32 GB RAM, Nvidia GPU with CUDA); a real Nanosurf
  Naio AFM and Naio STM for measurements; prior work on STM image simulation,
  fast data generation, ML DFT.
- Submission (Not verified, from [research](sources/2026-12-11-research-prior-hackathons.md)): due Thu 2026-12-17
  23:59 EST; ~2-minute video, 1-2 page summary, code; everything submitted must be open.
- Wanted: one shared Anaconda env, one shared private git repo, one shared KB.

## Judging (what we optimise for)
- 2026 stated focus: "domain understanding, physical significance, and solution robustness"; rubric not disclosed
  ([research](sources/2026-12-11-research-prior-hackathons.md), Not verified).
- 2024 general prize: organisers scored 0-5 on innovation, technical execution, difficulty, teamwork,
  presentation ([2024 paper](sources/2026-12-14-mic-hackathon-2024-paper.md)). Assume similar unless 2026 says otherwise.
- Sponsor awards (Nanosurf, Asylum AFM/SPM, Anthropic agent-instrument, ...) are picked separately.
- Site re-read 2026-12-14 (home, about, awards, sponsors, organizer Q&A; by a web-fetch subagent): the judging
  quote above is on the organizer Q&A page. There is no stated 2026 theme; recurring terms are AI for microscopy,
  imaging/spectroscopy/automation, autonomous experimentation, digital twins, active learning, open and
  reproducible workflows. The awards page lists more prizes than our
  [research table](sources/2026-12-11-research-prior-hackathons.md) (JEOL, DECTRIS, Constructor, NanoMEGAS,
  Thermo Fisher, regional awards). The challenge texts are only on Miro and are not in the KB yet.
- 2026 timeline (site, read 2026-12-14): challenges on the Miro board from 14 Dec; final presentations and submissions 17 Dec;
  jury judging 18 Dec to Jan 2027; awards announced Jan 2027.

## Success criteria
Not defined yet.
