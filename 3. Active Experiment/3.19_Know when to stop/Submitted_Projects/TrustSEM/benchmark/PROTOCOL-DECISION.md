# Written protocol (preregistration) of the three decisions (16 Dec ~19:45, written BEFORE computing)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers, rules and verdicts are unchanged.

**Already seen (it is not a blind test):** we explored "two tones" on the complete dataset against the error of counting dark
pixels. Never against the error of the random forest.

**Signal:** eta = Otsu separation (variance between the two classes / total variance) on the photo normalized (1-99) and
smoothed (gauss 1). Risk = 1 - eta. It does not use masks.

**Test 1 (the signal):** on the internal predictions of B (cheap BSE, seed 12345), abstain on the 50 % with highest risk.
**Passes** if the error of the accepted ones drops >= 1 pp with respect to all AND P5 (chance within each specimen) gives p <= 0.05.

**Policy (the one the program executes), fixed without looking at errors:**
1. Requests cheap BSE. If eta >= T_baja -> ACCEPTS.
2. If not, REQUESTS ANOTHER VIEW (high-dwell BSE). If eta of that photo >= T_alta -> ACCEPTS the fraction of the expensive view.
3. If not -> ABSTAINS.
T_baja and T_alta = median of eta of the 4 TRAINING photos in each view (they use neither masks nor test photos).

**Passes** if the error of the accepted ones is lower than that of a random policy with the same amounts of extra views and
abstentions per specimen (p <= 0.05) and the coverage is >= 50 %.

**If it does not pass:** the program keeps the three outputs, declared EXPERIMENTAL AND NOT VALIDATED, and the main result
remains the measurement of B accepting everything. Neither thresholds nor signal are changed after seeing the numbers.
**Internal bench only.** The policy is not evaluated on the held-out evaluation: that would be looking at it a second time.

## Result (16 Dec ~20:00): DOES NOT PASS
Signal: at 50 % coverage 12.91 versus 13.96, P5 p=0.213 (P2 p=0.309).
Policy: coverage 54 % (10 accept directly, 14 request another view, 11 of them abstain), error of the accepted ones 14.34 versus
13.96 accepting everything and 13.77 at random (p=0.671); 85 % of the accepted ones err by > 5 pp; cost 15.6x.
Correction during the analysis: the first version of `diagnostic_decide.py` wrongly assigned the training specimen of
each row (it gave 13.79, p=0.37). The program in the bench was correct; once corrected, the 24 rows match. Rule unchanged.
