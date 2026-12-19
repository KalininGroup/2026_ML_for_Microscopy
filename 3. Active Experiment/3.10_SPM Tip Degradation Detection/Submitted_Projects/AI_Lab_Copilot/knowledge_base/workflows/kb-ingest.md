# KB ingest

Use when asked to incorporate a specified source into this project's KB.
Follow the shared [protocol](../protocol.md). Work from the project root.

1. Identify the user-selected source. Read it in manageable parts if necessary.
   Preserve the original. A requested local source may be copied into
   `knowledge_base/raw/` without overwriting an existing original; record a
   new version separately.
   For external sources, preserve the URL, title, date/version, and accessed
   date; retain an appropriate snapshot only within the requested scope.
2. Create or update a summary in `knowledge_base/sources/`, recording the
   original reference, coverage, key findings, limitations, and relevant
   project implications. If only part could be read, identify that coverage.
3. Update only the affected topic pages, gotchas, and plans. Add proposals as
   proposals; a claim in a source is not automatically verified or an accepted
   architectural choice. Preserve contradictions for resolution.
4. Update [the source index](../sources/index.md) and other affected navigation.
   Append one short ingest entry to [the log](../log.md).
5. Check the saved references and report what changed, main findings, and any
   unanswered question. An explicit ingestion request already authorizes its
   ordinary KB writes; do not stop for routine confirmation.

Do not copy arbitrary conversation history or unrelated local files. Do not
force a fixed number of takeaways, pages, or cross-links.
