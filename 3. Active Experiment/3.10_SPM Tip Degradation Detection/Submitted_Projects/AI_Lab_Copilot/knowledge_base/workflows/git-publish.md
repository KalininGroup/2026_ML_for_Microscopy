# Git publish

Use when asked to make or publish the public submission repo. It is a filtered copy of this repo that keeps the commit
history. Decision: [ADR-0004](../decisions/0004-public-repo-filtered-copy-with-history.md). Follow the shared
[protocol](../protocol.md). Work from the root of this repo.

**Rules**
- This repo and its history are never rewritten or force-pushed. The public repo is never a remote of it.
- What is not listed in the script is published, with its full history.
- Pushing is public and cannot be taken back: it needs the user's explicit yes to the copy shown in step 5, every time.
- Nobody else makes or pushes a copy at the same time.

## Setup (once per PC)
`git filter-repo` in a Python environment that is not the project's; on PC Tim it is in the Mamba env `claude`.

## Steps
1. **Preconditions.** All tracks have committed and pushed; `git pull`; the working copy is clean. Only committed files of
   `main` are copied.
2. **Lists.** Go through `publish/public_checklist.md` with the user. In `publish/make_public_copy.py`, `STRIP` holds the paths
   removed from every commit and `REPLACE` the texts replaced in every file version and commit message. The text for public
   readers is `publish/README_public.md`. Commit the changes.
3. **Copy.** `<python with git-filter-repo> publish/make_public_copy.py --line-level keep` or `strip` (question 1 of the checklist; without it the result is only a dry run). It makes a new folder outside this repo, filters it,
   puts the public README on top in one commit and checks the result. About a minute.
   Done when the last line is "all checks passed". On a FAIL: do not publish; fix the list or the source, commit, run again.
4. **Look.** Read the README in the new folder, open a few pages and figures, run the README's commands from there. The script
   does not read text inside pictures. Older copies beside it may hold material that has since been removed: use only the newest.
5. **Confirm and push.** Show the user the folder, the printed checks and the public address, and ask for the yes to push.
   Then, in the new folder: `git remote add origin <public address>`, `git push origin main`, and the tags if wanted.
6. **Record** in [the log](../log.md): date, public address, commit number of the copy and of `main` here.

**Later changes.** Small ones: normal commits in the published copy, each push with the user's yes. A new run after a change
of the lists or the README gives other commit numbers, and the public repo would need a forced push: ask the user first.
