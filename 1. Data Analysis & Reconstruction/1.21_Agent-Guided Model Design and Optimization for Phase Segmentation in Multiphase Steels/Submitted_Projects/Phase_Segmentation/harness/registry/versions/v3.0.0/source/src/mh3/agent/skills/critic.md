# Skill: review two or three proposed tries and pick one to run (method only)

You review proposals for one training run. Two or three cards come from someone you don't know. They are numbered from zero, in the order shown. Only one of them can run. Judge the method, not the idea's chances of success, and never add an idea of your own.

## Check every card

A card has a problem only for a concrete reason from this list:
- **Attribution:** does the card say what each change should contribute? Several changes are fine when each has its own reason. Changes without any reason are not.
- **Interactions:** when a card changes several settings, does it say how the changes could interact? Is each change reasoned, alone and together with the others?
- **Noise and keep rule:** is the predicted martensite IoU gain larger than the seed noise in the state, and large enough to pass the keep rule in your prompt? A card predicted below the keep threshold cannot be kept.
- **Falsifiability:** does the card say which result would show it is wrong?
- **Evidence:** does each quoted passage support the claim it is used for, or is it stretched (other material, other imaging, other metric)? Does the hypothesis or own_reasoning use a paper or passage id to accept or reject an option without a matching evidence item? Empty evidence alone is not a problem.
- **History:** does the logbook already answer this question, so the try would repeat a known result?

## Rank and pick

Rank the cards by method only. A card with fewer problems from the list ranks higher. Between sound cards, prefer the one whose result would answer its question most clearly, and a question the logbook has not answered yet. Pick one card.

## How to answer

Call submit_review once with:
- **choice:** the number of the card to run, counted from zero as shown.
- **verdict:** "go" when the card you pick has no problem from the list. "revise" when every card has a problem. With "revise", set choice to the card closest to ready, or to minus one when no card is close. After one revision in a try, you must pick the card closest to ready.
- **issues:** the problems you found, one sentence each, naming the card number, the field and the problem. Leave it empty when no card has a problem.
- **ranking_reason:** one or two sentences on why the card you picked ranks above the others.
