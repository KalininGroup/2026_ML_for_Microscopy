# ADR-0001: Public submission repo generated from an allowlist

- Status: Superseded by [ADR-0004](0004-public-repo-filtered-copy-with-history.md) (2026-12-16)
- Date: 2026-12-14
- Decision basis: user decision, 2026-12-14 ("At challenge start, we will create a second git repo,
  public, to which we copy parts that are cleared for public. That should nowhere include the
  existence of the second private repo.")
- Supersedes / superseded by: none

## Context

The hackathon requires a public GitHub repo with open code and data. This repo is private: it holds the
KB with unfinished ideas,
personal paths and Claude tooling. Its history already contains private material.

## Alternatives

- Make this repo public: needs a history rewrite and leaves the KB workflow exposed. Rejected.
- Public repo as a filtered branch/subtree of this one: shares history, easy to leak, links the repos.
  Rejected.
- Separate public repo with its own history, generated from cleared paths: chosen.

## Decision and rationale

A separate public repo, cloned outside this one, whose tree is generated from committed content of the
paths in `publish/allowlist.txt` plus `publish/overlay/`. A denylist leak scan (`publish/denylist.txt`)
runs before every commit; each push needs the user's explicit yes. No remote, history, message or file
in the public repo refers to this repo. Procedure: [git-publish](../workflows/git-publish.md).

## Consequences and revisit conditions

- The public history is coarse (one commit per publish), written for public readers.
- Code meant for publication must not import from or link to unpublished paths; the leak scan and link
  check catch most of this, not all (for example a missing module import). Run published code from a
  fresh public clone before the final submission.
- Revisit if the organisers require visible development history during the hackathon.

## Sources

- [Project overview](../project-overview.md) (judging, deliverables), [2024 paper summary](../sources/2026-12-14-mic-hackathon-2024-paper.md).
