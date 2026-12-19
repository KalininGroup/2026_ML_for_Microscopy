---
ai: claude-code
date: 2026-12-17
status: draft
---
# Sources for scout-built skills

All ideas were rewritten in our own words; no sentence was copied. Every source below is MIT (repo licence from the GitHub API, as recorded in `v3/scout2/report.md` and `repos.tsv`; LICENSE files themselves were not opened). Nothing was taken from an AGPL source (ShZhao27208/Aut_Sci_Write was read by the scout but not used here) or from the repo with no licence (yatan123/paper-figure-walkthrough). Local copies read: `v3/scout2/fetched/`.

| Our file | Source repo | File (skill) | Licence | Commit | Idea taken |
|---|---|---|---|---|---|
| validate-result.md | github.com/MatthewJWhittle/ml-wisdom-skills | validate-results/SKILL.md | MIT | 169daa34 | Primary score plus fixed guard checks that can block a win; read overall plus slices; slice collapse under an overall gain is a guard failure; tiny slices are hints; quote only the precision the full set supports |
| validate-result.md | github.com/lyndonkl/claude | causal-inference-root-cause/SKILL.md | MIT | c30b3319 | Regression to the mean: the top of several close results tends to fall back |
| run-outcomes.md | github.com/MatthewJWhittle/ml-wisdom-skills | design-experiment/SKILL.md | MIT | 169daa34 | Keep, discard or inform as outcomes; decide in advance what would support, rule out or leave a result open; a winning configuration does not isolate one component's effect |
| deepen-broaden-pivot.md | github.com/Orchestra-Research/AI-Research-SKILLs | autoresearch/SKILL.md | MIT | 773a5294 | Direction after reflection (deepen, broaden, pivot, conclude) with criteria; a lessons list of what not to repeat; confirmatory vs exploratory labels; do not try random changes when stuck. Left out: never-stop, timers, messaging |
| deepen-broaden-pivot.md | github.com/MatthewJWhittle/ml-wisdom-skills | run-objective-loop/SKILL.md | MIT | 169daa34 | Prefer the simpler change when gains are tiny |
| claim-audit.md | github.com/wanshuiyin/Auto-claude-code-research-in-sleep | paper-claim-audit/SKILL.md | MIT | cc50a8d9 | Failure list: best seed reported as the result, config mismatch between compared entries, fewer runs than claimed, relative delta arithmetic, scope overclaim |
| claim-audit.md | github.com/K-Dense-AI/scientific-agent-skills | scientific-critical-thinking/SKILL.md | MIT | 157fc7be | Keep missing reporting apart from evidence that something was not done; look for uncertainty and denominators before judging |
| critic-reversal.md | github.com/lyndonkl/claude | scout-mindset-bias-check/SKILL.md | MIT | c30b3319 | Reversal test: would you accept the same kind of evidence if it pointed the other way; objections used only one way |
| critic-reversal.md | github.com/lyndonkl/claude | bayesian-reasoning-calibration/SKILL.md | MIT | c30b3319 | Likelihood ratio: evidence about as likely under the hypothesis and its negation is not diagnostic |
| critic-reversal.md | github.com/andrewgleave/skills | critical-reasoning/SKILL.md | MIT | 87a5d18c | State the strongest version of a claim before criticising it |
| critic-reversal.md | team repo, branch `origin/feat/t5-agent-loop` | src/mh3/agent/skills/critic.md | team (Andrei) | branch head read 17 Dec | The frame, the five revise reasons and the output form, kept unchanged in meaning; reasons 1 to 5 reuse his wording |
| field-errors.md | github.com/MatthewJWhittle/ml-wisdom-skills | cv-error-analysis/SKILL.md | MIT | 169daa34 | Slice the errors; say plainly when the score and the job disagree; the first fix is one lever. Left out: the evidence-to-fix table (it points at menu families) |
| field-errors.md | github.com/hamelsmu/evals-skills | error-analysis/SKILL.md | MIT | 22418da2 | Note the first thing that went wrong; observations, not explanations; group notes only when the cause matches |
