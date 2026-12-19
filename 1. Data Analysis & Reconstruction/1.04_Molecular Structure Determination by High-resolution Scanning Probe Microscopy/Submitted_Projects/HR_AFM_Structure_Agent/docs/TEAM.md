# Team plan

## Roles (3–5 people works best; one person can hold two roles)
| Role | Owns | Good fit |
|---|---|---|
| **Lead / integrator** | Repo, merges, scope, the final demo | Swathi (agent + eval experience) |
| **AFM / chemistry expert** | Reading images, ground-truth labels, checking structures | physics/chemistry student or postdoc |
| **Simulation** | ppafm set-up, SMILES → 3-D, parameter tuning | computational physics/chemistry |
| **ML / vision** | Segmentation, classifier, learned model if time allows | CV/ML person |
| **Story & submission** | Video, doc, Miro board, slides, poster | anyone with clear writing |

**The AFM/chemistry expert matters most to recruit**, because without one we can't validate structures.

## Post for Slack (#team-formation) and Miro
> **Team for Challenge 1.4: AI agent for HR-AFM molecular structure discovery** 🔬🤖
> We're building a Claude agent that looks at single-molecule HR-AFM images (meteorite / heavy-oil
> mixtures), proposes a structure, simulates it with ppafm and refines it until it matches.
> Repo + working baseline are ready.
> **Looking for:** someone who reads nc-AFM/CO-tip images or knows organic chemistry, someone
> with ppafm/DFT experience, and an ML/CV person. Remote is fine.
> Based in Vienna (TU Wien site). DM me!

## Working agreements
- Branch per person (`feat/<name>-<topic>`) and a short PR to `main`. Lead merges.
- Stand-ups at 09:00, 14:00 and 19:00 CET (5 min, on Slack huddle): done / next / blocked.
- Results go in `results/<date>_<who>_<what>/`, and big files go in the shared drive, not git.
- Never commit API keys, `.env` or raw data.
