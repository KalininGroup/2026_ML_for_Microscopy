# Read where the errors sit
Role: analyst, and main when a run has finished. Use when: a run has finished with status `ok`, before the next run is planned; read its `errors` field, and use the per-field scores when you need every field.

A run result carries `errors`: `vs_reference`, `within_noise`, `worst_fields` and `signed_fraction_error_pp_by_true_fraction`. The per-field scores list every validation field of a run, worst first: field id, its score, `true_frac`, `pred_frac`. Use the table in your prompt, or `inspect_errors(run)` if you have that tool. Each field is far noisier than the aggregate. Read in this order.

1. **A few fields or all?** Compare the worst fields with the aggregate. If a few sit far below the rest, the aggregate moves with those few. Name them by id.
2. **Systematic or scattered?** A signed fraction error with the same sign in all three groups (low, mid, high true fraction) is a bias. A sign or size that changes in step with the groups depends on what the field contains. Mixed signs without order is scatter.
3. **Check the denominator.** A score on a field with a small `true_frac` swings with a handful of mistakes. Look at it before you call a low score a failure.
4. **Compare like with like.** A field got better or worse only against the same field in the reference run. If the reference is a kept run, look at its per-field scores too: the table in your prompt, or `inspect_errors` if you have that tool. If the reference is the baseline mean, there is no per-field table: say the comparison is missing.
5. **Same fields or new ones?** The same worst fields in both runs point at the fields themselves (hard content, doubtful labels). New worst fields point at the change.
6. **One field is an anecdote.** A pattern needs several fields that agree. Write how many of how many show it. A pattern found after seeing the result is a question for the next run, not a finding.
7. **The noise band is for the aggregate.** It says nothing about one field.
