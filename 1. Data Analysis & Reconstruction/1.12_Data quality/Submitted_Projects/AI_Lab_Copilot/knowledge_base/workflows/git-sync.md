# Git sync

Use when asked to sync, commit, merge or push. Both PCs work on `main` and push to `origin`, so every push is
also a merge. Follow the shared [protocol](../protocol.md). Work from the project root.
Invoking this workflow authorizes the commit, the merge with `origin`, and the push. It does not authorize
force-pushing or rewriting history.

## Steps

1. **Survey.** Run `git status`, `git branch --show-current` and `git fetch origin`. Note which local files
   changed and how far local is ahead of or behind `origin`. If a merge or rebase is already in progress,
   finish it in step 4 before starting anything new.
   Done when you know what is staged, unstaged and untracked, and the ahead/behind counts.
2. **Commit local work.**
   - Stage tracked changes plus untracked files under `knowledge_base/`, `.claude/skills/` and
     `environment.yml` by explicit path.
   - List any other untracked files and ask whether to include them.
   - Leave untracked anything `.gitignore` covers (`CLAUDE.local.md`, `.claude/settings.local.json`) and any
     secrets.
   - Commit with a message that names what changed (for example `KB: ingest 2024 paper; DTMicroscope how-to`).
   - If nothing changed and nothing is behind, report "in sync" and stop.
   Done when `git status` shows only the untracked files the user chose to leave.
3. **Merge.** Run `git merge origin/main`, which creates a merge commit; `pull.rebase` is false.
   `.gitattributes` gives `log.md` and the KB index files git's built-in `union` driver, so their
   appended lines merge without conflicts. Check them anyway in step 5.
   Done when the merge reports success or lists the conflicted files.
4. **Resolve conflicts** file by file with the rules below. Read both sides and the merge base
   (`git show :1:<path>`, `:2:` ours, `:3:` theirs), write the merged file, then `git add` it.
   If a conflict can't be settled by a rule, keep both versions, mark the dispute in the text, and
   ask the user.
   Done when `git diff --name-only --diff-filter=U` is empty.
5. **Verify.**
   - No conflict markers: `git grep -nE '^(<<<<<<<|=======$|>>>>>>>)' -- knowledge_base .claude`
     returns nothing.
   - Union-merged files have no duplicate lines and keep their order rules (see below).
   - Every relative `.md` link in the changed KB files resolves to an existing file.
   - If the merge needed manual resolution, append one `sync` entry to [the log](../log.md) naming the
     resolved files, then `git commit` to complete the merge.
   Done when all checks pass and `git status` is clean apart from untracked files the user chose to leave.
6. **Push** with `git push origin <branch>`. If the push is rejected because `origin` moved, go back to
   step 1. Never use `--force`.
   Done when `git status` reports the branch is up to date with `origin`.
7. **Report:**
   - the commits made, and what came in from the other PC;
   - each conflict and how it was resolved, plus anything left for the user;
   - the push result.
   - If `environment.yml` changed, tell the user to run
     `conda env update -n microhack -f environment.yml --prune` on both PCs.
   - Remind them to `git pull` on the other PC.

## Conflict rules for the shared KB

The KB is the same project memory edited on two PCs. A good merge keeps **both** machines' knowledge.
Choosing one side drops a finding.

| File | Merge rule |
|---|---|
| `log.md` | Append-only: keep every entry from both sides and order all entries by timestamp, oldest first. Drop exact duplicates. |
| `*/index.md`, `index.md` | Union of lines and table rows, deduplicated, in the file's existing order (sources by date). |
| `current-task.md` | One handoff, merged by meaning. Combine "completed" lists and open questions. Take the newest `Updated:` timestamp. Rewrite "next action" and "working state" so they're true after the merge. Keep it under about 100 lines. If the two sides name different objectives, ask the user. |
| `decisions/NNNN-*.md` | Two new ADRs with the same number: keep the one already on `origin` and renumber the local one to the next free number. Fix links to it and its row in `decisions/index.md`. Never edit an accepted ADR's context, decision or rationale. |
| `sessions/*.md` | Snapshots are immutable. On a filename clash, rename the local one with a `-2` suffix and fix its links. |
| Topic pages (`gotchas.md`, `project-overview.md`, `patterns.md`, `architecture.md`, `concepts/`, `sources/`, `plans/`) | Merge by section: union of entries. If the same entry was edited on both sides, combine the facts and keep the most advanced status that has evidence (for example `RESOLVED (date)` over `OPEN`). For contradictory claims, keep both with their sources and add `Disputed:`; protocol says to preserve unresolved disputes. Take the newest `Updated:` date. |
| `raw/*` | Originals are never merged. If both sides changed one, keep `origin`'s at the path and save the local one as a new dated file. Mention it in the report. |
| `.claude/skills/*`, `workflows/*` | Merge the instructions by meaning. Ask the user if the two versions prescribe different behaviour. |
| `environment.yml` | Union of dependencies. Where pins differ, keep the stricter one and flag it. |
| Code and notebooks | Resolve by understanding the code. For `.ipynb` files, merge the cell sources and drop the outputs. If unsure, ask. |

Line-ending warnings (`LF will be replaced by CRLF`) come from `core.autocrlf` and are harmless.
