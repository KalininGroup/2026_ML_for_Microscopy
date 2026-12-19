# How we track progress

The [plan](plan-1.21.md) says **what** each task is. GitHub holds **where it stands**:

- **Board:** [Challenge 1.21](https://github.com/users/andreisticlaru/projects/1). One card per task, columns Todo / In Progress / Done.
- **Tracker issue:** [#29](https://github.com/andreisticlaru/microscopy-hackathon-3/issues/29). Its sub-issues are the tasks T1–T14 (#15–#28), with a progress bar and a table of requirements R1–R20 → tasks.
- **Labels `R1`…`R20`** on each task issue show which requirements it covers. A requirement is met when all its tasks are closed.

## The workflow

1. **Start a task:** you're its assignee. Move its card to **In Progress**.
2. **Work on a branch** off `dev` (see CLAUDE.md, "Git workflow").
3. **Open a PR into `dev`** with `Closes #<task issue>` in the body. If the PR does only part of the task, write `Part of #<task issue>` and leave the issue open.
4. **Merge the PR.** The issue closes and the card moves to **Done** by itself.
5. **No code?** (e.g. T9, T14): move the card to **Done**, which closes the issue, and leave a one-line comment saying what was done.
6. **Blocked or running late?** Comment on the task issue. Everyone sees it there.

**When is a task done?** When its PR is merged into `dev` and the owner confirms the requirements it covers are met. Code that only sits in an open PR is not done yet.

`dev` is the repo's default branch for the hackathon; that's what makes `Closes #N` work for PRs into `dev`. At submission we merge `dev` into `main` and switch the default back to `main`.

## From your terminal

Claude Code reads the board freely, but **asks before changing anything** on it (cards, issues, comments). That rule is in CLAUDE.md.

The board is a GitHub page, but everything also works with the `gh` CLI (or by asking Claude Code):

```sh
gh issue list --assignee @me                         # my tasks
gh issue view 29                                     # tracker + progress
gh project item-list 1 --owner andreisticlaru        # the whole board
gh issue list --label R8 --state open                # what's left for requirement R8
gh issue comment 19 --body "blocked on T6"           # report on a task
```

## Setup (once per laptop)

Paste this prompt into Claude Code, opened in your local `microscopy-hackathon-3` folder:

```text
Set me up for our team's progress tracking for challenge 1.21. Read docs/tracking.md first.
1. Check that the GitHub CLI is installed (`gh --version`). If not, tell me how to install it on my OS and stop.
2. Check `gh auth status`. If I'm not logged in, or the token lacks the `project` scope, run
   `gh auth refresh -h github.com -s project` (or `gh auth login -s project`) and tell me the one-time code to enter in the browser.
3. Verify access: `gh project view 1 --owner andreisticlaru` and `gh issue view 29 --repo andreisticlaru/microscopy-hackathon-3`.
4. Run `git fetch` and confirm that `dev` is the default branch (`gh repo view --json defaultBranchRef`).
5. Show me my open tasks (`gh issue list --assignee @me`) with their goals, and which requirements (R labels) each covers.
6. In 3 lines, remind me of the workflow: branch off dev, PR into dev with "Closes #N", done = PR merged and the covered requirements met.
Don't change any files, issues or board items during setup.
```
