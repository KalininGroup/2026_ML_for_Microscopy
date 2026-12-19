---
description: Claim a task (usage: /claim T005)
---
Claim task $ARGUMENTS for me (HACK_USER from CLAUDE.local.md).
1. `git fetch origin` and look at `origin/main:tasks/` for a file starting with `$ARGUMENTS`. If it exists with another owner or `status: doing`, stop and tell me.
2. Check the id parity: max takes odd ids, sam takes even ids. Warn if it does not match.
3. If the file does not exist, create it from `tasks/_TEMPLATE.md`; ask me for the title if I gave none.
4. Set `owner`, `status: doing`, `branch: <me>/$ARGUMENTS-<slug>`.
5. Show me the diff and the commit you would make (only that task file). Commit and push only after I say go.
6. Then propose the worktree command: `git worktree add ../<repo>-$ARGUMENTS -b <branch> origin/main`.
