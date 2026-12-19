# What the AFM agent was really optimising

**Challenge 1.3, Decision-making forensics.** An LLM agent chose, 100 times, one of
20 candidate patches of an AFM scan. We reconstruct its preference function from the
recorded trace alone, and test it by predicting choices it never showed us.

## The short answer

**Inside one run the agent is strongly predictable; between runs it is a different
agent.** Within a run, a conditional logit (McFadden 1974) over 12 features of each
offered patch predicts 29%, 27% and 49% of that run's own choices under five-fold
cross-validation (n=100 decisions per run, random choice 5%), and 29 of the last 90
decisions when trained only on the earlier ones (32%, 95% Wilson interval 23-43%).
Nothing transfers: trained on two runs and tested on a third it reaches 28 of 100
(20-38%), and leave-one-run-out pools to 46 of 300 (15%, 11-20%).

What each run optimises is a **region of the image plus a taste for a kind of patch,
both chosen afresh each run**. Averaged over the three runs the content weights point
in unrelated directions, with cosines of -0.27, -0.14 and -0.34 between pairs of runs:
one run prefers high-entropy patches, another low-entropy ones.

## The decisive evidence

**The same questions, different answers.** The organisers gave nine of the ten traces
the *same* 100 menus, in the same order. We found this by locating all 20,000
candidate patches in the scan; the match is exact, and the located centre of each
chosen patch equals the recorded position in 1000 of 1000 decisions. Two GPT runs
therefore answered identical questions. They agreed **1 time in 100**, where chance
alone gives 5 (binomial P(<=1) = 0.04). No single ranking of patches, however
complicated, produces both runs.

**The locality is clustering, not path-following.** The rule "go to the candidate
nearest to one of your own picks" predicts 84 of 300 choices (28%, 23-34%) using each
run's earlier picks, and collapses to 7 of 200 with another run's picks and to about
5 of 100 with random points. That looks like an agent retracing its steps, and it is
not: the same rule built from each run's **later** picks, which cannot have caused the
earlier choice, does just as well (86 of 294 against 82 of 294). Each run settles into
one part of the image and stays there; the order of visits carries little.

**How much can one utility explain?** Searching for the single linear utility that
makes the chosen patch the menu argmax most often, we rationalise 31, 31 and 54 of 100
decisions in the three runs. Coin-flip choices on the same menus reach 9 of 100 by
fitting noise with 12 weights, and the organisers' simulated agents reach 100 of 100.
A fixed utility is a fair description of a single run and a poor one of the agent.

## Evidence that the method works

We wrote the controls down before fitting the GPT choices, and all five pass
(`results/controls.json`). A planted utility with three known weights, generated at
three noise levels with four repetitions each, comes back: at the noisy level 10.5 of
12 weights fall inside their 95% bootstrap intervals, the three planted features are
in the top four by weight in every repetition, the signs are right, and the cosine to
the planted direction is at least 0.91 at every noise level. Coin-flip choices give 8
of 100, choices permuted across steps 8 of 100, and shuffling the candidate order of
the features 56 of 1000: all at chance. A zero feature matrix returns exactly
100 ln(1/20) and exactly zero weights.

Two of those criteria were rewritten after the control fired, and the record is in
`LOG.md`: single-draw interval coverage was replaced by coverage averaged over four
repetitions, and the magnitude criterion by a scale-free one, because a ridge penalty
shrinks weights and single draws miss nominal coverage. At the near-deterministic
noise level coverage is still only 9.25 of 12, which is why we report weight
directions and rankings rather than magnitudes.

Independently, the seven **simulated** agents supplied by the organisers (objectives
not disclosed to us) are all recovered above chance on held-out decisions, n=30 each:
"brightest patch" 83%, "dimmest" 87%, "flattest" 90%, "most anisotropic" 70%, and 50%,
40% and 33% for the three whose rules we did not identify. The first two are nearly
deterministic in the raw data: the chosen patch has the highest mean amplitude in the
menu in 99 of 100 decisions of sim 0, and the lowest in 99 of 100 of sim 1. We did not
author those traces, and the same code reads them correctly.

## Limits

1. Within-run predictability and run-specific taste cannot be fully separated from the
   spatial clustering: a run that stays in one region will also seem to like whatever
   that region looks like. The past-versus-future test shows the locality is not
   sequential, but it does not tell us whether region or content comes first.
2. The rationalisable fractions (31, 31, 54 of 100) are search lower bounds, not the
   exact Houtman-Maks index.
3. The trace carries no text: the pickles hold patches, indices and positions only. A
   comparison between what the agent said it was doing and what it did therefore
   cannot be made from this data, and we do not make it.
4. We looked at per-feature hit counts for all traces, including the test run, before
   fitting. Feature selection itself used cross-validation inside the training runs
   only, and the held-out numbers come from one run of the final scripts.
5. The features are hand-made: 10 patch statistics, 2 about the position in the
   candidate list, 3 spatial. A richer representation might find content structure we
   missed.
6. Three runs is a small sample for the claim that the agent re-rolls its objective.
   The claim rests on 100 paired decisions on identical menus, not on three numbers.

## Figures

`figures/fig1_preference_function.png` fitted weights with intervals and each
feature's held-out contribution; `fig2_accuracy_vs_baselines.png` accuracy within and
across runs against random, single-feature, slot-only and content-only baselines;
`fig3_controls.png` plants recovered, nulls at chance, the organisers' simulated
agents; `fig4_same_menu_two_answers.png` the same menu answered differently by two
runs, and the clustering tests.
