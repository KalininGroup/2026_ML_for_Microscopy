# Answers for the submission form

**Project title**
Twin Referee: auditing a microscope digital twin against 14 laws of physics

**Problem number**
3.9 (TEM-view Physics Audit)

**Description** (497 characters; the limit is 500)
TEM-view, this hackathon's digital twin, breaks 7 of 14 laws of electron microscopy; scripts, for one, get noise-free images at any dose. In a pre-registered test, Claude chose an autofocus dose that fails every time once the noise is on, in 5 of 5 runs, and a working dose in 5 of 5 after reading Twin Referee's report. An agent runs experiments through MCP, plain code gives every verdict against limits fixed in advance, and sources are checked live with Valency MCP. Six patches fix all seven.

**Modality / theme tags**
TEM/STEM, Digital Twin, AI agents, Valency MCP, Claude API credits

**Keywords**
digital twin, physics audit, agentic AI, MCP, falsification, electron microscopy, shot noise, Debye-Waller, knock-on damage, benchmark
integrity

**Number of team members**
1

**Public code link**
https://github.com/tammy357/microscopy-challenge-3.9 (link the final commit: .../tree/<commit>)

**Live page**
https://tammy357.github.io/microscopy-challenge-3.9/court/ (replay, verify in the browser, and ask Claude about the record)

**Video**
YouTube, unlisted

**Write-up**
docs/summary.pdf in the repository

**How AI was used**
Built by one person with Claude (Anthropic, Opus 5.5) as an AI assistant. Claude wrote most of the code and text and ran the experiments
under my direction. I chose the challenge, set the goals and the rules, checked the results, and repeated the first six checks
independently in Colab. The verdicts come from code, not from Claude. Through the Claude API, Claude Sonnet 5.5 was the agent in the pre-registered dose test,
Opus 5.5 and Haiku 5.5 repeated it (exploratory), and Haiku, Sonnet and Opus were tested as referees against the code, every call with a
hard spending cap and a ledger. On the court page, Claude Haiku 5.5 answers visitors' questions from the page's own record, through a
small server that keeps the API key off the page, and the page's own code checks every number in each answer against the entry it cites.
Valency MCP found the paper behind every law, and the referee's own code checks every source live through MCP Bond.
