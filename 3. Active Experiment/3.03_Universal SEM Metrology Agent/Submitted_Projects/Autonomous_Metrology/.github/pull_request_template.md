## What changed
<!-- one or two sentences; which module -->

## Harness numbers (before -> after)
<!-- same command on main and on this branch; paste both summary.md tables -->
Command: `uv run python -m microscopy.harness --module <module> --source <fake|fixtures|live> --seeds ...`

| | before (main) | after (this PR) |
|---|---|---|
| main metric | | |
| est_live_s | | |
| writes | | |
| touch_alarms | | |

## Checklist
- [ ] `uv run pytest` and `uv run ruff check` pass
- [ ] No tuning on holdout seeds (seed % 5 == 0)
- [ ] Public interface in TASK.md unchanged, or the affected owners are tagged
- [ ] No `.env`, keys, or big files (`runs/`, fixtures) committed
- [ ] Did not call `submit`, `start` on a scored challenge or `give_up`
