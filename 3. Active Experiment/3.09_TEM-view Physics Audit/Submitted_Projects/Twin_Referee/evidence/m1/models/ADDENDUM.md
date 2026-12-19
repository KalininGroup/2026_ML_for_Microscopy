# Addendum to the M1 pre-registration: other models (exploratory)

Written on 17 December 2026, after the pre-registered runs with Claude Sonnet 5.5 and before any run with another model.

The pre-registered test (`../PREREGISTRATION.md`) is about one model. Here we repeat the same task with other Claude models, to see
whether the result is a quirk of one model or what tuning on a noise-free twin does to any of them. This part was not planned in
advance, so it is exploratory and is reported as such.

- **Models:** Claude Opus 5.5 and Claude Haiku 5.5.
- **Arms:** unguarded and guarded only, five runs each. These two are the comparison that matters; the repaired arm needs no judgement,
  since the repaired twin's scores already fail below 20 e/Å².
- **Everything else is unchanged:** the same task text (read from the pre-registration), the same tools, menu, limit of eight tests,
  dose tables, truth (TEM-view with its own noise switched on) and success rule (nine or more in ten).
- **Spending:** a hard cap per model (`--cap`), set when running; the ledger in each model's folder records every call.

Outputs go to `evidence/m1/models/<model>/`, never into the pre-registered folders.
