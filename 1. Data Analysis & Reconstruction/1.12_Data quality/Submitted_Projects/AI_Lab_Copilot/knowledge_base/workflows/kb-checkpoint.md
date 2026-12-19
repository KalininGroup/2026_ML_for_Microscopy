# KB checkpoint

Use when asked to checkpoint, save a handoff, or prepare to end/clear a session.
Follow the shared [protocol](../protocol.md). Work from the project root.

1. Read [current task](../current-task.md) and the relevant maintained pages.
   Review the session's actual outcomes and available evidence. Distinguish
   work completed, attempted, proposed, and still pending.
2. Inspect the relevant workspace changes. When Git is available, inspect
   repository identity, branch/HEAD, status, and relevant diffs, including
   staged and untracked work. If Git belongs to a parent folder, keep inspection
   scoped to this project. Never stage or commit as part of checkpointing.
3. Update affected architecture, concepts, patterns, gotchas, source summaries,
   and plans under `knowledge_base/`. Record consequential decisions with
   rationale and evidence at `knowledge_base/decisions/NNNN-short-title.md`;
   allocate the next unused ADR number. Preserve superseded decision history.
   Save only information useful for continuation or future decisions.
4. Create a session snapshot using [the template](../templates/session.md) at
   `knowledge_base/sessions/YYYY-MM-DD-HHMMSS-short-slug.md`. Use a unique suffix
   on collision and a timezone-bearing timestamp inside. Include failed
   approaches when rediscovering them would be costly. Do not copy the full chat.
5. Update [current task](../current-task.md): current objective/status,
   completed and verified work, active-plan link, blockers, next concrete
   action, working state, and a link to this checkpoint. Update the plan index
   and topic indexes where necessary. Do not mark the product task complete
   merely because a session is ending.
6. Link the snapshot from [sessions](../sessions/index.md). Append one short
   timestamped checkpoint entry to [the log](../log.md), linking the snapshot
   and noting meaningful changed pages.
7. Read back the saved handoff, snapshot, and changed critical records. Check
   their links, status consistency, and evidence references. Confirm that a
   reader without the chat can identify the next action and required files.
   This is a targeted handoff check, not a full KB audit or a new product-test run.
8. Report the checkpoint path, next action, validation result, and any unsaved
   or unverifiable information. Distinguish historical test results from tests
   just run. If any required write failed, say the checkpoint is incomplete.

Leave the conversation open for the user to clear or close. If nothing has
changed since the last checkpoint, verify the existing handoff and report it;
do not manufacture duplicate history.
