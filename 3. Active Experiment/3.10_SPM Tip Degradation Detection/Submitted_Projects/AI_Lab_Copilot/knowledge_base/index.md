# Knowledge base index

Shared project memory for HackathonNSF (Nanosurf / Microscopy Hackathon 3).
Start Claude Code in the project root, not in this folder. Opening this folder
as an Obsidian vault is optional.

## Operating
- [protocol](protocol.md) - shared KB rules
- [current task](current-task.md) - current handoff, one active task
- [log](log.md) - append-only operations history
- messages: [track T to supervisor](messages/t-to-supervisor.md); the answers are in `messages/supervisor-to-t.md`

## Project
- [project overview](project-overview.md) - goal, scope, constraints, timeline
- [architecture](architecture.md) - current system design
- [patterns](patterns.md) - conventions
- [gotchas](gotchas.md) - risks, failures, fixes

## Topic indexes
- [plans](plans/index.md) - living plans and future work
- [sessions](sessions/index.md) - checkpoint snapshots
- [decisions](decisions/index.md) - ADRs
- [concepts](concepts/index.md) - domain knowledge
- [sources](sources/index.md) - summaries of originals in `raw/`

## Templates
- [decision](templates/decision.md), [session](templates/session.md)

## Workflows
- [kb-checkpoint](workflows/kb-checkpoint.md), [kb-resume](workflows/kb-resume.md),
  [kb-query](workflows/kb-query.md), [kb-ingest](workflows/kb-ingest.md),
  [kb-lint](workflows/kb-lint.md), [git-sync](workflows/git-sync.md),
  [git-publish](workflows/git-publish.md)

| Operation | Command |
|---|---|
| Save a handoff before ending a session | `/kb-checkpoint` |
| Orient a fresh session | `/kb-resume` |
| Ask about recorded knowledge | `/kb-query your question` |
| Incorporate a source | `/kb-ingest source-path` |
| Audit the knowledge base | `/kb-lint` |
| Commit, merge with the other PC, push | `/git-sync` |
| Publish cleared files to the public submission repo | `/git-publish` |
