# KB lint

Use when asked to lint, audit, or repair the knowledge base.
Follow the shared [protocol](../protocol.md). This audits documentation and
handoffs, not application code correctness.

1. Inspect the KB structure and Markdown links. Identify broken targets and
   maintained notes unreachable from the root index through navigation links.
   Source originals and templates are exempt from individual backlink checks.
   Ignore example links inside fenced templates; do not treat prose examples
   as existing files. Check heading anchors when present.
2. Check current-task completeness, its active plan and latest-checkpoint
   references, ADR statuses and supersession links, gotcha statuses, dates,
   source provenance, and contradictory descriptions of current state.
3. Flag oversized startup/index pages, duplicated knowledge, stale guidance,
   lost decision rationale, and likely secret values without reproducing them.
   Age alone does not prove staleness. Distinguish mechanically checked links
   from semantic claims that still need evidence or a user decision.
4. Verify the five adapters in `.claude/skills/` exist, their names match
   their folders, and each resolves to its canonical workflow and the protocol.
   Check that the root `CLAUDE.md` routes to the correct KB files.
5. Report findings by impact with file references and proposed corrections.
   Lint is read-only unless the user requests fixes. For an explicit repair
   request, apply supported KB fixes, preserve decision/history semantics,
   leave disputed facts unresolved, recheck, and log the meaningful changes.

A clean lint means the checked structure is consistent, not that all project
claims are true. State the audit's coverage and anything not verified.
