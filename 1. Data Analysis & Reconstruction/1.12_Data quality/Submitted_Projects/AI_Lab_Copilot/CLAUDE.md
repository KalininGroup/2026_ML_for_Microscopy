# Project instructions

Work from the project root. Project memory lives in `knowledge_base/`.
Keep implementation files outside that directory.

At the start of a session, read:
1. `knowledge_base/protocol.md`
2. `knowledge_base/index.md`
3. `knowledge_base/current-task.md`

Then read only the topic pages relevant to the user's current task.
Use the shared workflows in `knowledge_base/workflows/`:
`kb-resume`, `kb-checkpoint`, `kb-query`, `kb-ingest`, `kb-lint`, and
`git-sync` (user-invoked: commit, merge, push, KB conflict rules) and
`git-publish` (user-invoked: export cleared files to the public submission repo).
If skill discovery is unavailable, read the corresponding workflow file directly.

Save significant decisions and discoveries as they arise. Before ending or
clearing a session, checkpoint and verify the saved handoff. Checkpointing
saves files; it does not stage, commit, push, or clear the conversation.

The KB records project knowledge; check current code and evidence before
acting on a claim. Follow the user's current request when it changes a saved
plan, and update that plan's status accordingly.

## Project specifics

- Two users, three Windows workstations with the same hardware, one shared private repo. Machine names (use
  these, not numbers): **PC Tim** (formerly "PC 1"), **PC Nick** (formerly "PC 2"), **PC 3** (added 2026-12-15, looked after by both users). Older KB pages still say PC 1 and PC 2. Repo:
  `origin` = https://github.com/TimS57gtw/MicroHack_3.git. `knowledge_base/` and
  `.claude/skills/` are the shared memory and tooling: they sync through git.
  Per-machine Claude memory (`~/.claude/projects/...`) does not sync; put
  anything the other machine needs into the KB.
- `git pull` before starting work and before `/kb-resume`; checkpoint, then
  `/git-sync` when the user asks to commit or push.
- Python: conda env `microhack` (Python 3.12), defined by `environment.yml`. Never bare `python`.
  The interpreter path differs per PC: it is in the untracked `CLAUDE.local.md`. New dependency:
  add it to `environment.yml`, then `conda env update -n microhack -f environment.yml --prune`
  on both PCs.
- The real Naio AFM/STM is optional; do not assume hardware access in plans or code.
- Hackathon working mode: the rules in `knowledge_base/plans/2026-12-15-milestone-plan.md` take precedence over
  plugin skills and hooks (superpowers, ponytail and similar).
  - No git worktrees and no feature branches: all sessions on a PC share one working copy on `main`.
  - No brainstorming or planning skill for a work package the milestone plan or a track page already specifies;
    build it. Ask only when the done-check is unclear.
  - Each package ends with its `__main__` self-check printing "all checks passed"; no separate test suite or
    test-first cycle unless the package asks for one.
  - Commit only your own files, in one step with the paths named: `git commit -m "..." -- <paths>`.
  - Coordination messages from the session `Hack_Supervisor` are sent on the users' behalf. Merging, pushing and
    destructive actions still need a person.
