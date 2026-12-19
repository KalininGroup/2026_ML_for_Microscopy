# ADR-0004: Public repo as a filtered copy with the commit history

- Status: Accepted (accepted by the users 2026-12-16)
- Date: 2026-12-16
- Decision basis: user decision of 2026-12-16, 16:45, and acceptance of this text at 18:00, both relayed by
  `Hack_Supervisor`
- Supersedes / superseded by: supersedes [ADR-0001](0001-public-repo-generated-from-allowlist.md)

## Context

The hackathon requires a public repo. ADR-0001 planned a separate repo with fresh history, built from an allowlist,
that never mentions this one. The users now want the development history to be visible as evidence of the teamwork and
of the workflow with agent sessions and a shared knowledge base. A read-only audit of all commits found no passwords or
keys, but organisers' share links with access tokens in two files and some notes that should stay internal.

## Alternatives

- Allowlist copy with fresh history (ADR-0001): safest, but hides the history and the workflow. Rejected.
- Make this repo public: the tokens and internal notes are in its history, and removing them would mean rewriting a repo
  that three PCs work in. Rejected.
- Fresh clone, unwanted paths removed from every commit, published as a new repo: chosen.

## Decision and rationale

- `publish/make_public_copy.py` makes a fresh clone outside this repo and filters it with `git filter-repo`. All commits
  keep their message (apart from the replacements below), author, author date and commit date; a commit whose files were all removed stays as an empty commit. Commit numbers
  change.
- Removed from every commit: the raw export of the organisers' challenge board (share links with tokens, e-mail addresses
  of third parties), the note on the university cluster, notes on unpublished earlier work, one notebook and a logo, the
  script itself and the users' checklist. The users may add paths before the final run.
- Replaced in every file version and commit message: token strings, mentions of the unpublished earlier work, the name of
  a third person, a Windows user name in paths.
- One commit is added on top: the README for public readers, with one part per challenge (3.10 and 1.12).
- Kept: code, results, knowledge base, session notes and agent skills. This is a denylist: what is not listed is published.
- The copy is used only if the script ends with "all checks passed".
- This repo and its history are never rewritten or force-pushed, and the public repo is never a remote of it.
- Each push to the public repo needs the user's explicit yes.

## Consequences and revisit conditions

- A forgotten item is published, where the allowlist would have left it out. The users therefore go through a checklist
  before the final run. What has been public once must be treated as public for good.
- The existence of this repo is no longer hidden, unlike in ADR-0001.
- Commit numbers quoted in knowledge-base pages do not match the public repo; numbers in commit messages are translated.
- Links to removed pages are dead in the public copy.
- The [git-publish workflow](../workflows/git-publish.md) describes the new procedure. `README.md` and the project
  instructions (`CLAUDE.md`) still describe the allowlist; the latter is for the users to change.
- Revisit if an updated public version is needed after the strip list has changed: that would require a forced push to the
  public repo.

## Sources

- [ADR-0001](0001-public-repo-generated-from-allowlist.md), [git-publish](../workflows/git-publish.md),
  [gotchas](../gotchas.md), `publish/make_public_copy.py`.
