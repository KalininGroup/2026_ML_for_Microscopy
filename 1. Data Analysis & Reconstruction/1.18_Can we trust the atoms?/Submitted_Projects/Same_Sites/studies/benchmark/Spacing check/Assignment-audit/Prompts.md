# Prompts for testing a scientific claim

These are prompts I wrote for this project. I found no original Beal prompt in the [OpenAI mathematics repository overview](https://github.com/openai/math#how-the-results-were-produced) or its [family 385 formalization guide](https://github.com/openai/math/blob/main/lean/docs/385.md). Do not attribute these prompts to the model that produced the Beal result.

## 1. Start with a mathematical question

> Take a named open problem and write its exact statement with all domains and quantifiers. Identify the strongest known partial results and their assumptions. Cite primary sources. Look for an equivalent formulation or a sharper intermediate claim. State which cases it covers and which cases would remain. Try to break that claim on the smallest possible examples. If it survives, give a proof with each external dependency named. For every finite reduction, derive the bound first, then supply replayable code. Mark any unsupported step as a gap. Stop short of claiming a solution if the gap remains.

## 2. Make our measurement question precise

> A detector reports two lists of atomic column coordinates from the same labelled field, before and after smoothing. The scorer matches one-to-one within two pixels, maximizing the number of matches and then minimizing total distance. A reference spacing is available if both endpoints match. Can any F1 threshold strictly below one guarantee retention of a particular spacing, even when matched position error is zero and both lists have the same number of measurable pairs? Prove it or construct an explicit counterexample. Check that the construction obeys the actual scorer. Explain what changes if field size is fixed.

## 3. Ask a skeptical reviewer to find an artifact

> Start from the archived detections and labels. Could the missing spacing be an artifact of how detections were assigned to labels? Derive a necessary and sufficient test across all assignments with the largest match count. Then restore the distance tie-breaker. Distinguish a missing candidate, competition for a shared candidate, and an ambiguous input assignment. Try to falsify the rule by enumerating every small bipartite graph. Supply a second algorithm that uses a different characterization. Report every disagreement, including examples that weaken the proposed claim.

## 4. Turn a retrospective result into a prospective test

> At inference, you have only the raw field, its filtered version, calibration and detector outputs. You have no reference labels. A microscopist specifies a target spacing before analysis. Propose a way to flag a measurement for review, and give the strongest simple rival. Include a rule that always measures on the raw image. State the minimum assumptions under which a warning can work. Construct two observationally indistinguishable cases with different correct decisions if the assumptions are inadequate. Specify one additional observation that would distinguish those cases. Show its acquisition or review cost. Fix a primary loss, comparison budget, independent specimen unit and result that would end the project before seeing new outcomes.

## 5. Design an independent replication

> You have the problem statement, original data, split definitions, scoring rules and full record of prior results, including the failures. Write your own proposal before reading anyone else's recommendation. List every input actually inspected and all missing evidence. After both proposals are recorded, exchange them. Identify the strongest objection to each. Choose a test whose possible outcomes favor different explanations. Freeze the protocol and separate prior examples from fresh specimens. Give the shortest accurate claim the results could support if the method fails.

For this project, the first two reviewers should use the same evidence inventory and the same challenge brief. Include the results of the failed learned warning. In any new prospective study, withhold new outcomes until the protocol is frozen. Mathematical agreement does not validate real measurements.
