# Project rules (read at the start of every session)

Two people, max and sam, each running several Claude sessions. These rules keep us out of each other's way.

## Who am I
Read `CLAUDE.local.md` (gitignored) for `HACK_USER`. If it is missing, ask before writing anything.
Then read the last entries of `notes/<me>.md`, then `ROADMAP.md`, then `CONTRACTS.md`.

## Ownership by directory
| path | owner | rule |
|---|---|---|
| `src/hack/area_a/` | see ROADMAP | only its owner writes here |
| `src/hack/area_b/` | see ROADMAP | only its owner writes here |
| `notebooks/<me>/`, `notes/<me>.md` | that person | never edit the other person's |
| `src/hack/common/`, `CONTRACTS.md`, `pyproject.toml`, `CLAUDE.md` | shared | small separate commit, announced to the other person first |
| `ROADMAP.md` | lead | edited only at sync points |
| `tasks/T*.md` | task owner | max = odd ids, sam = even ids |

## Sessions and branches
- One Claude session = one git worktree = one branch. At session start, run `git worktree list` and `git branch --show-current`.
  If this folder is already in use by another session, stop and say so.
- Branch names: `<me>/<task-id>-slug`, e.g. `max/T003-consensus`. Create with
  `git worktree add ../<repo>-T003 -b max/T003-consensus origin/main`.
- Keep branches short (1-2 h). `git pull --rebase origin main` before starting and before pushing.

## Tasks
- One file per task in `tasks/`, copied from `tasks/_TEMPLATE.md`. Before starting, check that nobody else owns it.
- Claim = set `owner` and `status: doing`, commit only that file, push. Use `/claim`.

## Git
- **Never commit or push without an explicit go from the human.**
- No mention of Claude or AI in commit messages or PR descriptions, and no Co-Authored-By trailer.
- Never commit data, results, large files or secrets. If `uv.lock` conflicts, take main's version and run `uv lock`.

## Code and data
- All paths go through `hack.common.paths` (`DATA_DIR` env var, default `./data`). Outputs go to `paths.results(...)`.
- Dependencies change only through `uv add`. Run things with `uv run ...`.
- 3D volumes: load one at a time (`hack.common.io.read_tiff` memory-maps). The placenta volumes are 537 MB each.
- Results come from `scripts/`; notebooks explore. Notebooks are paired with a `.py` twin (jupytext); outputs are stripped on commit.

## Style
- No emojis in docs, notebooks or messages.
- Write in plain English. Notebooks explain what is shown, not just show it.

## End of session
Append 3-5 lines to `notes/<me>.md` (done, next, gotchas). Use `/handoff`.
