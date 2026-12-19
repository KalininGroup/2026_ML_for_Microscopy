# Choose the model of a sub-agent role (B3 only)
Role: main. Use when: a sub-agent role keeps failing, keeps reaching its call limit, or does simple work again and again.

In this track you set which model runs the researcher, the analyst or the critic. You do this with choose_model. Your own model stays the same for the whole track.

1. **Read the numbers first.** The state has the line "Model use per role and model so far". Per role and model it shows calls, errors, rejected cards, tokens, seconds, cost and the calls each run used of its limit. Read it before you choose.
2. **When to choose.** Call choose_model when a role keeps failing, when it keeps reaching its call limit, or when its work is simple and repeats. Otherwise leave the models as they are.
3. **Give a reason.** Name the numbers that made you choose, in one line. The reason goes into the log.
4. **How long a choice holds.** A choice holds for the role's next calls until you choose again. A new choice starts the role's failure count again.
5. **What code does on its own.** After a failed call, code moves the role one model up for its next call. Each further failure in a row moves it one more. A call that works ends the streak.
6. **Leave the run scores out.** Whether a run was kept says something about the idea, not about the model that helped plan it.
