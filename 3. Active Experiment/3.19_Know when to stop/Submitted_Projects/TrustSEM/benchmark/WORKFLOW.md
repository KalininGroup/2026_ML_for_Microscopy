# Workflow (since 16 Dec)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers and rules are unchanged.
One cycle = one small question. Another one is not started without noting down the previous one.

1. **Question** (coordinator, Claude Code): `CHALLENGE-3.19.md` (complete official challenge, always) + `BIG-PROMPT.md` with measurements and what has already been tried. Without interpretations (echo effect).
2. **Ideas** (council, `archive/ai-council/consejo.sh`): 5 roles, anonymous review and chair. They do not run code.
3. **Choose** (Claude + the coordinator): maximum 2 ideas.
4. **Preregister** before measuring: how it is computed and what result refutes it.
5. **Measure** only on the internal bench. Doubt signals: abstention at 50 % (P2) and permutation within the specimen (P5).
6. **Review**: Fable looks for leakage and statistical traps.
7. **Note down**: written protocol (preregistration), Obsidian (01, 02, 03), summary of `submission/`. Upload to the repo with the coordinator's OK.

## Tree exploration (separate from the council)
The council gives opinions; the tree **tests**. Each AI receives `PROMPT-TREE.md` and a branch (A measure, B doubt, C request view):
`benchmark/launch_tree.sh <modelo> <nombre> <rama>`. They do not see each other. The coordinator verifies the findings
(3 seeds), merges what is new into `TREE.md` and, if there is time left, launches another generation from the best nodes.

| Council role | Model |
|---|---|
| Sceptic (contrarian) | openai/gpt-6-astra |
| Root (principles) | deepseek/deepseek-v4-pro |
| Optimist (expansionist) | xiaomi-token-plan-sgp/mimo-v2.6-pro (expires on the 16 at midnight) |
| Outsider | nvidia/nvidia/nemotron-3-ultra-550b-a55b |
| Practical (executor) | google/gemini-4-hydrogen; if it does not respond, anthropic/claude-sonnet-5-5 |
| Chair and final reviewer | anthropic/claude-fable-5-2 |

Limits: the held-out evaluation has already been seen and decides nothing; n = 3 specimens; API spending only with OK.
