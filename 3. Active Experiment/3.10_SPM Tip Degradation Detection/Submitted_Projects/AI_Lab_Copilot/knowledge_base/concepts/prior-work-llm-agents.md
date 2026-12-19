# Prior work: LLM agents / MCP for microscopes and lab instruments (2026-12-15, 13:08-13:20)

Updated: 2026-12-15. Prior-work scout agent (PC 1, about 13:08-13:20, short web search). [V] = agent read the page, [U] = snippet only; not re-checked by us. Licences must be re-read before reuse in the public repo. Overview: [prior work](prior-work.md).

Scope: the "Language-model layer" of the scan co-pilot overview (MCP server exposing tip estimate, quality chain,
events, goal, diagnostic cuts, tip exchange, wait-for-event; Claude Code as lab agent).
[V] = page, paper, or code read by me. [U] = search snippet or recall only.

## Top finding: SDK version trap [V]
- PyPI `mcp` is at **2.3.0** (Python >=3.10). In 2.x `mcp.server.fastmcp` is removed: importing it raises
  ModuleNotFoundError ("FastMCP was renamed to MCPServer, `from mcp.server.mcpserver import MCPServer`, or pin
  'mcp<2'"). Every hackathon/AILA example found below uses the v1 import `from mcp.server.fastmcp import FastMCP`.
- Neither `mcp` nor `anthropic` is installed in env `microhack` (checked by import). Add one of them to
  environment.yml: either `mcp[cli]<2` (copy the examples as they are) or `mcp[cli]>=2` (write against MCPServer).
- Separate package `fastmcp` (jlowin, v2+) is what asyncroscopy uses. It has a different API again. Choose one.

## Minimal server pattern (official SDK, MIT) [V]
```python
from mcp.server.fastmcp import FastMCP        # mcp<2 ; in mcp>=2: from mcp.server.mcpserver import MCPServer
mcp = FastMCP("scan-copilot")
@mcp.tool()
def get_tip_estimate() -> dict:
    """Current tip radius/shape estimate with uncertainty."""
    return {...}
if __name__ == "__main__":
    mcp.run(transport="stdio")                # or "streamable-http" -> http://localhost:8000/mcp
```
Dev inspector: `mcp dev server.py`. Claude Code registration: `claude mcp add scan-copilot -- <python> server.py` [U].
Verdict USE AS-IS. Effort 0.5 h for the skeleton.

## Items (best reuse first)
| # | What | URL | Licence | Verdict | Effort | |
|---|---|---|---|---|---|---|
| 1 | Microscopy-LLM (MicHack-2 H-025): Claude Desktop + FastMCP stdio server over the pycroscopy DTMicroscope AFM digital twin (via Pyro5). Tools: `initialize_afm`, `get_full_scan(channels,direction,trace)`, `scan_individual_line(direction,coord,channels)`; plus a STEM server; ships `claude_desktop_config.json` | github.com/JosepCru/Hackathon-2025_MCP-Server-With-Claude | none stated | ADAPT (template; same twin we already have) | 1 h | [V] code |
| 2 | MCP for FerroSim / AFM twin (H-016): FastMCP stdio, tools `initialize_microscope`, `get_scan_area`, `perform_full_scan`, `scan_line`, `move_tip(x,y)`; tested from Gemini CLI | github.com/Vani-Nigam07/mic-hackahton-mcp | none stated | IDEA ONLY (tool naming) | - | [V] code |
| 3 | AILA repo, `Results/MCP/server.py`: FastMCP port of AILA. Tools `Code_Executor(code)`, `Image_Analyzer(...)`, `Image_optimizer(baseline)` (GA PID tuning over real Nanosurf `nanosurf.SPM()` scans) | github.com/M3RG-IITD/AILA | MIT | IDEA ONLY; do not copy the code-executor tool | - | [V] tree+grep |
| 4 | TEM Agent / team05 (LBNL, 2025-26): 4 FastMCP servers (microscope, 4D camera, Distiller DB, Crucible), Claude Sonnet 4.5 through Claude Code, no code generation, only predefined tools. Images go to disk, the LLM gets text metrics (min/max/std, filename). ZeroMQ bridge to instrument PCs | github.com/foundry-mcp/team05-mcp-server, arXiv 2511.08819 | MIT | IDEA ONLY: design rules for our tool set | - | [V] paper+README |
| 5 | asyncroscopy (pycroscopy): FastMCP HTTP bridge that auto-registers every Tango device command as a tool, with block lists per class/command; native tools `list_devices`, `get_data_from_key` (Tiled); STEM digital-twin config | github.com/pycroscopy/asyncroscopy (docs: pycroscopy.github.io/asyncroscopy/mcp-server) | MIT | IDEA ONLY (too heavy: Tango+Tiled) | - | [V] docs+imports |
| 6 | Nanosurf Studio Python API in practice (H-004 "Alexa for AFM"): `nanosurf.Studio()`, `.connect()`, `spm.workflow.approach.start_approach()/start_retract()/abort()`, `laser_auto_align.auto_align_all()`, `imaging.start_imaging()` | github.com/Corteleo/TeamNanosurf_AFM_STT | none stated | IDEA ONLY: name our tools after these, keeps a later real-AFM path open | - | [V] afm.py |
| 7 | mrakitin bluesky-queueserver-mcp / bluesky-tiled-mcp (unofficial) | github.com/mrakitin/bluesky-queueserver-mcp | ? | SKIP (beamline stack) | - | [U] |
| 8 | PyVISA/SCPI MCP servers: mcpyvisa (FastMCP), labmcp-scpi (allow/deny lists, read-only mode), lablink-mcp, InstrMCP (QCoDeS+Jupyter, tested with Claude Code) | pypi.org/project/{mcpyvisa,labmcp-scpi,instrmcp} | ? | IDEA ONLY: read-only mode + allow-list as a safety switch | - | [U] |
| 9 | GridScope (H-045): LLM turns STEM goals into Python scripts checked on a digital twin | github.com/LambdaLearner/gridscope | ? | SKIP (code generation) | - | [U] |
| 10 | ChemCrow / Coscientist: tool-using LLMs for chemistry, cloud-lab liquid handling | see Literature | - | SKIP (context for the pitch only) | - | [U] |
| 11 | "AFMGPT", Nanosurf vendor MCP server | - | - | not found in search | - | [U] |

## Lessons for our tool set (from 1-5 plus literature)
- Expose high-level, safe, typed tools; no free-form code execution (TEM Agent rule; AILA's largest error class is
  generated-code errors).
- Return numbers and short text, not image arrays. A plot written to a file path is enough (TEM Agent token finding).
- Add a domain glossary as an MCP resource (TEM Agent: "tilt" vs "rotation" confusion fixed that way). For us:
  quality chain terms, tip radius, "event", the goal names.
- Gate irreversible actions (tip exchange, restart) with a goal/confirm argument, and log every call: AILA reports
  "sleepwalking" (the agent does more than asked) and instruction violations.
- Non-determinism: the same prompt gives different action sequences (TEM Agent). For the two-goal demo, script it
  and run it several times, or score it (AILA style: success over 3 trials, partial = 0.5, tokens, latency).
- A blocking `wait_for_event(timeout_s)` tool is not in any example found; ours would be new (the closest are
  scan-line tools). Keep the timeout short (stdio calls block the agent).
- Prior hackathon MCP projects (H-016, H-025, H-059) only wrap scan/read actions on a twin. None closes a loop on
  an event (detect, decide, act). That is our differentiator.

## Literature
- Mandal I. et al., "Evaluating large language model agents for automation of atomic force microscopy", Nat.
  Commun. 16, 9104 (2025); arXiv 2501.10385. https://pmc.ncbi.nlm.nih.gov/articles/PMC12521570/ [V]
  AILA (planner + AFM handler + data handler agents) and AFMBench (100 tasks). GPT-4o 65 % success, Claude-3.5
  error rate 51.6 % (mainly agent misselection); multi-agent beats single-agent (70 vs 58 %). Failure modes: code
  errors, sleepwalking, instruction violations, iteration limit, prompt sensitivity. Use: metric set and failure taxonomy.
- Pattison/Ercius et al. (LBNL), "TEM Agent ... LLMs for electron microscopy", arXiv 2511.08819 (2025). [V]
  MCP + Claude Code on a real TEM; qualitative demos only. Use: tool-design rules above.
- Diao Z. et al., "Integrating domain-specialized language models with AI measurement tools for deterministic
  atomic-resolution experimentation", arXiv 2602.20669 (2026). [V abstract] Fine-tuned small LM drives SPM,
  command accuracy 99.3 / 95.2 %, beats o4-mini on domain tasks. Use: argument that narrow, deterministic tools win.
- Diao Z. et al., "Leveraging LLMs and social media for automation in SPM", arXiv 2405.15490 (2024); and arXiv
  2401.13803 (GPT-4 writing code against in-house and vendor SPM APIs). [U] Command table as API reference.
- Zhu L. et al., "LAP: an agent-to-instrument protocol for autonomous science", arXiv 2606.03755 (2026). [V abstract]
  Says MCP lacks the agent-to-instrument edge; adds instrument cards with limits, reservations, operator-confirmation
  tokens for hazardous steps, typed results with units/uncertainty. Use: confirm token on `request_tip_exchange`,
  units + uncertainty on every returned number.
- Boiko D. et al., "Autonomous chemical research with large language models" (Coscientist), Nature 624 (2023);
  Bran A. et al., "Augmenting LLMs with chemistry tools" (ChemCrow), Nat. Mach. Intell. 6 (2024). [U]
  Tool-using LLM agents with documentation retrieval and instrument control; cited background only.
- Reviews: arXiv 2407.01603 (LLMs and agents in chemistry), arXiv 2508.14111 (agentic science survey). [U]
- Machine Learning for Microscopy Hackathon 2 (Dec 2025) submissions list:
  https://kaliningroup.github.io/mic_hackathon_2/submissions [V] (23 LLM/agent/AFM projects; H-004, H-016, H-025,
  H-045, H-059 relevant). 2024 code: github.com/KalininGroup/Mic-hackathon-2024-codes-publication [U].
