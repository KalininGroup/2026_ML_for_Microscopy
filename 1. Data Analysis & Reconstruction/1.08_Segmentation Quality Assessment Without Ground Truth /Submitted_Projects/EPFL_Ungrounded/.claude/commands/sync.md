---
description: Bring this branch up to date with main and report conflicts
---
1. `git status`: if there are uncommitted changes, list them and ask what to do before going on.
2. `git fetch origin && git rebase origin/main`. If a conflict appears in a file I do not own, stop and explain; do not resolve it by guessing.
   If `uv.lock` conflicts, take origin/main's version and run `uv lock`.
3. Run `uv sync` if `pyproject.toml` or `uv.lock` changed, then `uv run python -c "import hack"`.
4. Summarise what came in from main (commits, touched areas, changes to CONTRACTS.md or common/).
Do not push.
