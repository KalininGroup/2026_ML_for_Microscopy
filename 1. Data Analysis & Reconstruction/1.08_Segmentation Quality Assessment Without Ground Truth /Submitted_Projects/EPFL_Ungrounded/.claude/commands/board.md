---
description: Show the task board from tasks/*.md
---
`git fetch origin` quietly, then read every `tasks/T*.md` on origin/main and in this worktree.
Print one table: id, title, owner, status, branch, depends. Group by status (doing, todo, done).
Flag: tasks with `doing` but no recent commits on their branch, tasks whose dependencies are not done, id parity mistakes.
Also list `git worktree list`. Read only; change nothing.
