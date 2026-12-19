# How Mic-Hackathon 3 works (15–17 Dec 2026)

Official site: https://kaliningroup.github.io/mic_hackathon_3 (check it for any changes)

## Timeline
| When | What |
|---|---|
| Mon 14 Dec | Challenges released, Miro board opens. **Pick the challenge and post the team.** |
| Tue 15 Dec | Opening session on Zoom. Team formation closes. Hacking starts. |
| Tue 15 – Wed 16 | Mentorship on Slack/Zoom. Ask the challenge owner questions early. |
| Thu 17 Dec | **Final presentations + submission** |
| 18 Dec → Jan 2027 | Judging, then awards. Joint paper writing in 2027. |

## Rules that matter
- Teams of 1 or more. Mixed skills (ML, microscopy, physics, code) are encouraged.
- **Everything must be open:** code, data and results. Own datasets must be announced to the
  organisers and converted to the digital-twin format.
- Talks run on Zoom; collaboration happens on Slack and Miro.
- Last year's submissions were a **code repo, a short video and a doc** per team. Confirm this
  year's format on Slack on day 1.

## Awards that fit challenge 1.4
- **Best AFM/SPM project** (Asylum Research, $4,000): this is the direct target.
- **Best agent-driven instrument project** (Anthropic, Claude API credits): our Claude loop.
- **Overall winner** (Quantum Design, $7,000)
- **Best use of Valency MCP**, a free MCP that connects Claude to scientific papers. We could use it
  to find literature structures for comparison.
- **Best student team** (MSA Student Council): for student teams.

## Tools we were given
- **Claude API credits:** request them via the form linked on the API Credits page. Put the key in
  `.env` and share it **only** through a password manager or a private DM, never in Slack or git.
  Use `claude-sonnet-5-5` for routine runs and `claude-opus-5-5` only for hard molecules, which
  keeps the credits going further. Log the token use from `trace.jsonl`.
- **Miro:** the challenge board. Put the team card, problem statement, pipeline diagram and daily
  status there. The judges and the challenge owner can see it.
- **Slack:** for team formation, mentor questions and the challenge owner. Create a team channel
  and pin the repo link, the Miro frame and the Zoom link.

## Starter pack
The "Hackathon-Starter-Pack-Complete-Guide-Roadmap" wasn't available when this repo was created.
Add it to `docs/` and update `ROADMAP.md` to match its milestones.
