# Machine Learning for Microscopy Hackathon 3

**15–17 December 2026**, hybrid. Universidad Mayor de San Simón, Bolivia, is listed as a site.
Sources checked on 15 December 2026: [event site](https://kaliningroup.github.io/mic_hackathon_3/),
[detailed agenda](https://kaliningroup.github.io/mic_hackathon_3/agenda/),
[FAQ](https://kaliningroup.github.io/mic_hackathon_3/faq/),
[Organizer Q&A](https://kaliningroup.github.io/mic_hackathon_3/organizer-qa/),
[awards](https://kaliningroup.github.io/mic_hackathon_3/awards/),
[resources](https://kaliningroup.github.io/mic_hackathon_3/resources/),
[Miro board](https://miro.com/app/board/uXjVH5mMH78=/?share_link_id=878404743989) and the
organisers' repository [`KalininGroup/2026_ML_for_Microscopy`](https://github.com/KalininGroup/2026_ML_for_Microscopy).

## Dates and deliverables

The agenda is in EST (UTC−5). Bolivia is UTC−4; Central Europe is UTC+1.

| Milestone | EST | Bolivia | Central Europe |
|---|---|---|---|
| Opening, 15 December | 09:00 | 10:00 | 15:00 |
| Hackathon launch, 15 December | 10:00 | 11:00 | 16:00 |
| Team work, 16 December | all day | all day | all day |
| Organiser support on Slack and Zoom, 15–17 December | 09:00–17:00 | 10:00–18:00 | 15:00–23:00 |
| **Final submission** | **17 December, 23:59** | **18 December, 00:59** | **18 December, 05:59** |

Deliverables listed by the agenda (its submission procedure still reads "will be updated soon"
on 15 December):

- a **roughly two-minute video** about the project;
- a **one- or two-page summary** (Google Docs preferred);
- **code**: a GitHub link or a shared drive folder.

The FAQ requires all submitted **data, code and results to be fully open**. The dataset is already
public (CC BY 4.0); cite it. The software licence is a team decision.

Independently of the hackathon deliverables, the dataset defines its own machine-scored
submission (the `submission/` folder with bond counts and kinetic parameters for 150 movies,
scored by `score.py`). Where and how to hand that folder in is **not stated anywhere yet**: watch
the hackathon channels. See [`06-submission.md`](06-submission.md).

Judging runs from 18 December to January 2027; awards are expected about 2–3 weeks after the
deadline. Check the agenda for updates.

## How projects are judged

From the [Organizer Q&A](https://kaliningroup.github.io/mic_hackathon_3/organizer-qa/) (the only
published statement on evaluation):

> Submissions are judged by a multi-person panel using a non-disclosed rubric focused on domain
> understanding, physical significance, and solution robustness.

For 2.11 this means: show that we understand the phage–LPS system and the bond kinetics (not
only a classifier), that the inferred bonds and rates are physically meaningful (units, D(k)
ladder, koff vs kdig), and that the method is robust (validated on truth, across conditions,
with uncertainty).

## Awards that a 2.11 project can compete for

From the [awards page](https://kaliningroup.github.io/mic_hackathon_3/awards/) (15 December 2026;
"subject to sponsor policies"). Most prizes target instruments or techniques that 2.11 does not
use (AFM/SPM, STEM, correlative measurements, specific vendors, regional sites). Those open to
any challenge:

| Prize | Amount |
|---|---|
| Quantum Design Award (Overall Winner) | $7,000 |
| Outstanding application of AI to microscopy | $1,000 |
| Anthropic awards: Overall Winner, Overall Runner-up, best agent-driven instrument project | Claude API credits |
| Best Use of Valency MCP (literature search through an AI assistant) | $750 / $500 / $250 |
| The best student team | $500 + MSA 2027 Pre-Meeting Congress registration |
| npj Computational Materials Award | $200 |
| The best local team | $500 |
| Popular Opinion Poster Voting | TBA |

Several sponsor awards are listed as "TBA" or sponsor-chosen; check the page again before the
summary is written.

## Resources

From the [resources page](https://kaliningroup.github.io/mic_hackathon_3/resources/):

- **Slack** is the channel for questions to organisers and challenge contacts:
  [invite link](https://join.slack.com/t/mic-hackathon/shared_invite/zt-4jwkw8moj-_UYRwIcsIZgUjmk6KyM0dQ).
- **Claude API credits** can be requested through the
  [API credits form](https://kaliningroup.github.io/mic_hackathon_3/api-credits/).
- **Valency MCP** connects an AI assistant to the scientific literature (free for academics);
  it has its own prize. Optional for us.
- A short video on using Slack and Miro. A "Data Access & Submission Guide" video exists in the
  page source but is commented out (not published); do not rely on it.

## Board and team registration

Challenge 2.11 sits on the Miro board under *Problems board → 2. Physics Discovery* (second row,
first card). The other sections are *1. Data Analysis & Reconstruction* and *3. Active Experiment*.
The board was view-only through the shared link. The **Teams** frame asks each team to duplicate
the empty card with team name, challenge, members (with e-mail) and a GitHub repository; this is
done by hand in Miro. The FAQ allows solo teams.

A team repository already exists: [`willymenacho/Single_bond_kinetics`](https://github.com/willymenacho/Single_bond_kinetics)
(created 15 December 2026). It holds the dataset README, a short slide deck *"Single bond kinetics
from Bacteriophage particle diffusion"* (4 slides: project, bacteriophages, motion model), the
team's agenda (submission times in EST, Bolivia and Central Europe) and a generic
*Machine Learning Project Checklist* PDF. This project lives there on the branch
`pabloux/problem-2.11` (imported on 16 December 2026); its `main` holds a parallel line of work.
Which pipeline the team hands in, and which link goes on the Teams card, is a team decision
([`06-submission.md`](06-submission.md), part B).

Keep member contact details out of the public project documentation unless the team has agreed.

## Contacts

- Challenge 2.11 and scope questions — Horacio Andrés Vargas Guzman (ICMAB), hguzman@icmab.es.
  He is also the contact for challenge 1.26, built on the same Zenodo record.
- Dataset — Dario Valter Conca and Marta Bally, [Zenodo v0](https://zenodo.org/records/24957323).
- Event logistics — [organisers](https://kaliningroup.github.io/mic_hackathon_3/) and the
  [Slack workspace](https://join.slack.com/t/mic-hackathon/shared_invite/zt-4jwkw8moj-_UYRwIcsIZgUjmk6KyM0dQ).
  The open questions and the working assumptions that settle them are in
  [`00-problem-statement.md`](00-problem-statement.md#open-questions-for-the-challenge-contact).

## Computing

The FAQ says no GPU or cloud credits are provided; every challenge is meant to be solvable on a
standard machine. This project runs locally in the `hackathon-microscopia` conda environment
(see [`05-environment.md`](05-environment.md)).
