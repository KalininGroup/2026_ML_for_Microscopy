# CLAUDE.md

Team project for **Microscopy Hackathon 3** (ML for microscopy), Dec 15–17, 2026. Team of 4, Group 6. The challenge is chosen from the Miro board; record it under "Our project" below once we decide.

## Hard constraints

- **Deadline: Thu Dec 17, 11:59 PM EST** (= **Fri Dec 18, 05:59 Vienna**). Every task should move us toward a working demo before then. Prefer the simplest approach that works over the ideal one.
- **Everything must be fully open.** The repo will be public, so never commit API keys, `.env` files, tokens or private data. Read keys from environment variables.
- **Compute:** the TU Wien local node provides the GPU: a V100 on the JupyterHub (see "Compute" below).
- **What we submit:** a ~2-minute video, a 2-page summary, and a link to our code (GitHub). See [docs/submission-and-judging.md](docs/submission-and-judging.md).

## Official schedule (TU Wien local node, Vienna time)

All days in the Fachgruppenraum Physik @ Freihaus (DB01E15, https://maps.tuwien.ac.at/?q=DB01E15).

| When | What |
|---|---|
| Tue 15 Dec, 14:30 | Internal opening (mandatory) |
| Tue 15 Dec, 15:00–~17:00 | Official opening talks on Zoom (mandatory); 17:00 hackathon start; 21:00 local node closes |
| Wed 16 Dec, 09:00–21:00 | Full working day. International organisers on Slack/Zoom 15:00–23:00 |
| Thu 17 Dec, 09:00 | Local node opens |
| Thu 17 Dec, 15:00–18:00 | Local final presentations: the team picks one 10-minute slot, presents 2–3 min, the rest is questions and feedback |
| Thu 17 Dec, evening | Advised time to submit internationally |
| Thu 17 Dec, 21:00 | Local node closes |
| **Fri 18 Dec, 05:59** | **International submission deadline** (23:59 EST): ~2-minute video, 2-page summary, link to the code (GitHub). **The only hard deadline.** |

**Grade in TISS (optional):** attend both openings on 15 Dec (14:30 internal, 15:00 official), attend at least 50% of the hackathon, and give the short final presentation with the team on 17 Dec (one 10-minute slot, 2–3 min talk). Without a grade, none of this is required.

There is no official code freeze.

## Rules vs proposals

- **Rules** are only the official requirements (section 2 of [docs/plan-1.21.md](docs/plan-1.21.md), from the challenge proposal and Miro text) and the official schedule above. Team decisions are listed in "Our project → Team decisions" below (older ones also in the plan, section 3).
- **Everything else is a proposal.** Never present your own idea, an estimate, a schedule or anything from the old AI super plan as a rule, deadline or fact. Label it as a proposal (*super-plan proposal* for ideas from the deleted super plan).
- Each owner decides how to implement their task and writes their own sub-plan. We stick to the team plan and the project board.

## Compute

- **Laptops:** no NVIDIA GPU (Daniel's laptop has only Intel UHD 620). CPU only.
- **V100:** TU Wien JaaS DataLAB JupyterHub, https://hub.jaas.datalab.tuwien.ac.at (log in with your TU account). One Tesla V100-SXM2-32GB, driver 580.126.20, CUDA 13.0, 32 GB RAM. Open a terminal there and check `nvidia-smi` first; install PyTorch wheels built for CUDA 12.x or newer. Clone this repo into your home folder there, not into a course's `lectures/` folder. Get code onto it with `git clone`/`git pull` of this repo, not by uploading files by hand. Use it for training and sweeps, then commit only small results or weights. Keep notebooks free of hub-specific absolute paths.
- Never hardcode a hostname, username or absolute path from that machine in committed code. Use CLI arguments or environment variables.

## Team tooling (outside this repo)

- **Team Pulse** (live git and AI dashboard) runs from a separate `team-pulse/` checkout beside this repo, never inside it. Its key (`PULSE_KEY`) lives only in environment variables: never write it into any file in this repo.
- Team Pulse streams every teammate's *uncommitted* diffs to the hub. Don't keep secrets in tracked files, even before committing.

## What the judges reward

Domain understanding, physical significance and solution robustness. So:
- Tie every method to the physics of the microscope or sample. Say *why* it makes sense, not just that the metric went up.
- Test robustness: noise levels, different samples or settings, failure cases. Report where the method breaks.
- Prefer results we can explain over black-box results.

## Where things are

- [README.md](README.md): overview and folder map
- [docs/](docs/): schedule, rules, submission, prizes, links
- [tools/digital-twins.md](tools/digital-twins.md): the microscope simulators (DTMicroscope, TEM-view, EDMORE, Virtual SEM)
- [tools/claude-api.md](tools/claude-api.md): Claude API setup and the current API rules
- [tools/valency-mcp.md](tools/valency-mcp.md): literature search through MCP

When you need hackathon facts (dates, rules, links), read these files rather than guessing. If a fact isn't there, say so.

## Code conventions

- Python 3.10+. Notebooks are fine for exploration and the demo. Move reused logic into `.py` modules so notebooks stay short.
- Notebooks should run top to bottom on a fresh runtime: `pip install` cells at the top, no absolute local paths.
- Pin dependencies in `requirements.txt`.
- Fix random seeds so results are reproducible.
- Save the figures used in the video and summary to `figures/`, created by code rather than by hand.
- Use the libraries the simulators already provide (e.g. the DTMicroscope/pycroscopy stack) before adding new ones.

## Claude API rules

Follow [tools/claude-api.md](tools/claude-api.md). In short:
- Default model `claude-opus-5-5`. Use `claude-haiku-5-5` for bulk or iteration runs.
- Don't send `thinking` budgets, `temperature`/`top_p`/`top_k`, assistant prefill, or forced `tool_choice`; all return 400 on current models. Control depth with `output_config={"effort": ...}`.
- Images must be PNG, JPEG, GIF or WebP. Convert TIFF, DM4 and H5 first.
- For agents that drive an instrument, expose the simulator functions as tools (Tool Runner).

## Teamwork

- Four people commit to this repo. Keep changes small and focused, and work on branches so we don't overwrite each other.
- Follow "Git workflow" below for branches, commits and pull requests.
- Don't reformat or restructure files you aren't changing.
- Record decisions (chosen challenge, approach, who owns what) in "Our project" below so every session has the same context.

## Git workflow

Every person and every coding agent works this way. Commit messages follow [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/); branch names follow [Conventional Branch](https://conventional-branch.github.io/) and use the same type words as commits.

### Branches

- `main`: the final version. Updated only at the end, by merging `dev`. Never commit or push to it directly.
- `dev`: the shared working branch. Always start from the latest `dev`.
- One branch per feature or fix, made off `dev` and merged back into `dev` through a pull request.

```bash
git switch dev && git pull               # start from the latest dev
git switch -c feat/t2-metrics            # one branch per piece of work
# ... work, commit ...
git push -u origin feat/t2-metrics       # then open a PR into dev
```

Branch names are `<type>/t<N>-<short-description>`, where `t<N>` is the task from [docs/plan-1.21.md](docs/plan-1.21.md) the branch belongs to: lowercase, words joined with hyphens, no spaces or underscores, a few words long. One task can have several branches, so the task number groups them and the description tells them apart. Examples: `feat/t1-data-split`, `feat/t1-leakage-audit`, `feat/t2-metrics`, `fix/t3-ignore-label-in-loss`, `docs/t12-results-table`. A branch that belongs to no task drops the `t<N>-` part, e.g. `docs/branch-names`.

### Types (for branches and commits)

| Type | Use it for |
|---|---|
| `feat` | New functionality: a model, a tool for the agent, a script, a notebook |
| `fix` | A bug fix |
| `docs` | Documentation only (README, CLAUDE.md, `topic/`, comments) |
| `refactor` | Restructuring code without changing what it does |
| `test` | Adding or fixing tests or checks |
| `chore` | Setup and maintenance: dependencies, `.gitignore`, config |

### Commit messages

```
<type>(<optional scope>): <short summary>

<optional body: what changed and why>
```

- Summary: imperative mood ("add", not "added"), lowercase start, no full stop, under ~70 characters.
- Scope (optional): the part of the project the change touches: `data`, `model`, `agent`, `eval`, `figures`, `demo`.
- Use the body to explain *why*, when the summary isn't enough. Mention results when relevant (e.g. "martensite IoU 0.81 → 0.86 on val").
- One logical change per commit. Don't mix a fix and a new feature.

Examples:

```
feat(model): add U-Net baseline (B0) with Dice + CE loss
fix(data): exclude ignore label 255 from loss and metrics
docs(topic): add notes on the dataset paper
refactor(eval): move phase-fraction error into metrics.py
chore: pin torch and segmentation-models-pytorch versions
```

### Pull requests

- Target `dev`, never `main`. The PR title uses the same format as a commit message.
- Keep PRs small. Merge with **Squash and merge**, so every PR becomes one clean commit on `dev`.
- Before opening a PR, merge the latest `dev` into your branch and resolve any conflicts there.
- Never force-push `dev` or `main`. Delete a branch after its PR is merged.

## Progress tracking (board and issues)

The plan ([docs/plan-1.21.md](docs/plan-1.21.md)) says what each task is. The status lives on GitHub. More detail: [docs/tracking.md](docs/tracking.md).

- **Board:** https://github.com/users/andreisticlaru/projects/1 (project number `1`, owner `andreisticlaru`).
- **Tracker:** issue #29. Its sub-issues are tasks T1–T14 (#15–#28), one per task, with the owner as assignee.
- **Labels:** `R1`–`R20` mark the requirements each task covers.

**Always ask the user before changing the board or the issues.** That covers moving a card, closing or reopening an issue, ticking boxes, commenting, editing, assigning and creating issues. Say exactly what you would change, then wait for a yes. Reading is always fine.

### First-time setup (check once per session, before any `gh` board command)

1. `gh --version`: if `gh` is missing, tell the user how to install the GitHub CLI and stop.
2. `gh auth status`: the user must be logged in, and the token scopes must include `project`.
   - Not logged in: ask the user to run `gh auth login -s project`.
   - Missing `project` scope: run `gh auth refresh -h github.com -s project`, and give the user the one-time code it prints for https://github.com/login/device.
3. `gh project view 1 --owner andreisticlaru`: if access is denied, ask Andrei to add the user to the project.

### Reading progress

```sh
gh issue view 29                                   # tracker: progress bar + requirement table
gh issue list --label task --state all             # all tasks and whether they're closed
gh issue list --assignee @me                       # the user's tasks
gh issue list --label R8 --state open              # what's left for requirement R8
gh project item-list 1 --owner andreisticlaru      # board columns (Status)
```

### How progress gets updated

- **PRs:** a PR for a task goes into `dev` with `Closes #<task issue>` in its body, or `Part of #<task issue>` if it does only part. When it merges, GitHub closes the issue and moves the card to Done. (`dev` is the default branch during the hackathon, which makes this work.) Suggest this line whenever you write a PR body for a task.
- **Done** means: the PR is merged into `dev` and the owner confirms the task's covered requirements are met. A task with an open PR is not done yet.
- **Tasks without code** (e.g. T9, T14): the card is moved to Done by hand, which closes the issue, plus a short comment saying what was done. Ask first.
- **Starting a task:** offer to move its card to In Progress. To do it after a yes, look up the ids with `gh project item-list 1 --owner andreisticlaru --format json` and `gh project field-list 1 --owner andreisticlaru --format json`, then run `gh project item-edit`.
- **Blocked:** offer to comment on the task issue.
- Change task descriptions in the plan file and task status only on GitHub. Don't keep a second status list in the repo.

## Repo layout (planned; create these folders when the challenge is chosen)

```
src/          reusable Python modules (data loading, model, metrics)
notebooks/    exploration + the demo notebook
scripts/      CLI entry points: train.py, evaluate.py, make_figures.py
figures/      figures for the video and summary, generated by scripts/
data/         small samples only; big datasets are downloaded by a script, never committed
docs/, tools/ hackathon reference (already here)
```

## How to run (fill in when code exists)

```bash
conda create -n mh3 python=3.11 -y && conda activate mh3
pip install -r requirements.txt
python scripts/standin_data/fetch_data.py --out data/raw   # then prepare_data.py and to_plan_format.py: see scripts/standin_data/README.md
python scripts/train.py             # on the V100
python scripts/evaluate.py          # metrics + robustness tests
python scripts/make_figures.py      # writes figures/
```

## Our project

- **Team:** David, Andrei, Nick, Daniel
- **Challenge:** 1.21, Agent-Guided Model Design and Optimization for Phase Segmentation in Multiphase Steels (Heeju Ahn, SKKU). Chosen Dec 15. Data: DP800 benchmark of 170 SEM image and mask pairs (143 train, 20 validation, 7 internal test), labels ferrite, martensite and ignore. Deliver phase maps and phase-area fractions, and compare a common baseline (B0) with researcher-led (B1), single-LLM agent (B2) and task-dependent LLM selection (B3) on accuracy, phase-fraction error, researcher effort, run time and LLM resource use. Full text is in `Microscopy Hackathon 3.csv`, the short entry in [docs/challenges.md](docs/challenges.md).
- **Challenge repo / dataset:** everything sorted by source in [topic/](topic/README.md) (proposal, Zenodo record, paper, contact). The prepared 170-pair subset is not public yet.
- **Team decisions (Thu 17 Dec).** These are agreed; follow them, and don't reopen them without the team:
  - **Tracks:** B0, B2, B3. **No B1** (no time); state it as a limitation in the summary, since R6 asks for it.
  - **What B2/B3 may change:** only the fixed settings menu (`SEARCH_SPACE` in `src/mh3/config.py`), no free code changes. A stated limitation: the proposal says the architecture "is not restricted".
  - **Budget:** 4 tries per track, 8 minutes of training per try (as B0).
  - **Failed runs:** a crash or a run over 15 minutes counts as a try.
  - **Keep rule:** as in `keep_change()` in `src/mh3/config.py`: +0.005 martensite IoU, martensite fraction error at most 0.5 pp worse. The first try is compared with the B0 mean, later tries with the best kept one. B0 seed noise on split_v2 is ±0.002.
  - **Literature:** only Nick's tool (`src/mh3/literature`), at most 4 calls per try, the same for every track (R9). The dataset paper is hidden from it. **v3.0.0 adds a research phase before try 1 with its own 12 calls per track** (agreed by Andrei 18 Dec; the same for B2 and B3; the team must be told before the comparison run).
  - **Data:** `data/splits/split_v2.json` (overlapping fields kept together). `split_v1` is history only. B0 on split_v2: martensite IoU 0.803 ± 0.002.
  - **Where agents run:** on the TU Wien hub, from Andrei's account. Keys in `~/.mh3.env` with `MH3_ENV_FILE` pointing at it, never in the repo.
  - **Also decided earlier:** LangChain for every LLM call; one GPU job at a time.
  - **Still open:** which single LLM B2 uses, and which models B3 may pick from; whether the best configuration gets 2 extra seeds before the one test scoring.
- **Terms for the agentic system** (agreed 18 Dec; use these words in code, docs and talks):

  | Term | Meaning | Owner |
  |---|---|---|
  | **Framework** | LangChain (`create_agent`, middleware, tool plumbing). We build on it; we don't version it. | LangChain |
  | **Harness** (the agentic system) | Our code around the LLMs: the agent loop, the roles and how they connect, the judge's logic, the logbook, the evidence layer, how tools work. Our selling point. | us |
  | **Configuration** | What fills the harness without changing its structure: system prompts, briefing, skills, tool descriptions, limits (literature calls, tries, model calls), judge thresholds, model per role. | us |
  | **Agent** | Harness + configuration + model profile. B2 (one model for every role) and B3 (a model per role) are two model profiles. | |
  | **Environment** (setup) | The task the agent works on: data and split, settings menu, GPU and platform, B0 reference, training time. Not part of the agent. | the task |
  | **Run** | One agent in one environment with one seed. | |

  **Version numbers** (major.minor.patch): a change to the harness structure (loop steps, roles, who talks to whom, judge logic, a new kind of memory) is a **major** step (v1 → v2 → v3). A change to the configuration (skills, prompts, briefing, tool descriptions, budgets, thresholds, models per role) is a **minor** step (v1.2 → v1.3). A change that leaves behaviour the same (logging, fixes that change no decision) is a **patch** (v1.2.0 → v1.2.1). Edge cases: a new tool is major if the loop must change to use it, minor if it only joins a role's tool list; a new judge threshold is minor, a new judge rule is major; a bigger settings menu is an environment change, recorded but not a version. v1.x is the fixed pipeline (`loop.py`), v2.0 the free single agent (`loop_v2.py`, never run with an API key). The registry of versions that ran is `harness/registry/`. v3.0.0 (loop v2 with memory, sub-agent roles and the T7 skills) is the current harness; see docs/harness-v3.md.
- **Roles:** _TBD_
- **Git:** see "Git workflow" above (`dev` + `<type>/<description>` branches + Conventional Commits).
