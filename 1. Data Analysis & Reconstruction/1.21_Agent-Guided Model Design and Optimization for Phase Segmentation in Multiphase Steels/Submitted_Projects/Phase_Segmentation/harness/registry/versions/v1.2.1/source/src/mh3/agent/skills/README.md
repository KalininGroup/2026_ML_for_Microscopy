# Agent skills (T7)

One markdown file per workflow step. The loop reads them at the start of every LLM call, so a new or edited file takes effect on the next try without code changes. **The four texts here are first drafts**, not reviewed yet (leakage review: Nick). A missing file is skipped, and the logbook row lists it under `skills_missing`.

| File | Loaded by role | Step |
|---|---|---|
| `propose.md` | main | plan one try and write the hypothesis card |
| `research.md` | main, researcher | spend the 4 literature calls per try well |
| `critic.md` | critic | review a card for method problems only |
| `analyse.md` | analyst | interpret the numbers code computed after a run |

The mapping is `SKILLS_BY_ROLE` in `src/mh3/agent/loop.py`. Another folder can be used with `AgentLoop(skills_dir=...)` or `scripts/run_agent.py --skills-dir`.

Rules for every text (from [docs/agent-skill-sources.md](../../../../docs/agent-skill-sources.md)):
1. No leakage: how to reason, never what works for this steel, no paper names, no results beyond B0.
2. B2 and B3 load the same files.
3. Don't repeat what code enforces (menu, budget, literature cap, quote check, keep rule, verdict).
4. Short: the text is sent with every model call of its role.
