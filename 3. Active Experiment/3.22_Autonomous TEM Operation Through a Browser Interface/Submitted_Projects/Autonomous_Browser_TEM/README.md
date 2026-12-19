# AgentMicroscope: a vision-only DSPy agent operating a TEM digital twin

Author: Leonid Didukh (ledidukh@gmail.com)
Installation:

To run this tool one has to setup the dependencies. I used python

cd Microscopy/AgentMicroscope
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m playwright install chromium

The agent is use the LLM as backbone, so there are several means how to run it, either using claude_cli or external LLM/ Ollama. The agentic workflow was tested using claude_cli with opus model.

You need a logged-in Claude Code CLI. The CLI is found via $CLAUDE_CLI, then $PATH, then the usual install locations, including the binary bundled with the VS Code / VSCodium extension. Use --claude-cli /path/to/claude to point at a specific one. This solution consist of loop of agents, so user may define different models for specific agent.

If user wants to validate another model, then change the code in run_agent.py

dspy.LM("anthropic/claude-sonnet-5-5")    # reads ANTHROPIC_API_KEY
dspy.LM("ollama/qwen2.5vl:7b")            # local server at http://localhost:11434/v1




## Run

```bash
.venv/bin/python run_agent.py                                   # 
```

### Files: instrument vs. protocols

| File | What | Who writes it |
|---|---|---|
| `instruments/tem_twin.yaml` | twin URL, operator manual (`ui_guide`), **general safety constraints** | you, once per instrument |
| `protocols/*.yaml` | **example** protocols: shown to the planner as references for format and level of detail (`--examples`, `--no-examples`) and runnable with `--protocol` | examples |
| `runs/<ts>/protocol_taskNN.yaml` | the protocol the planner wrote for task NN, same format, re-runnable | the planner |

`protocols/03_au_hrtem.yaml` was written by Claude when this agent was first built. It is based on the twin's own
Lab 03 goals ("Scherzer focus (−60 ± 20 nm)", "Spread for coherence (α_s < 0.1 mrad)", Session report
"Goals: 2 / 2"). It is an example, not an official lab document.



### Live console (chat windows)

Every run starts a local web console at **http://127.0.0.1:8765/** and opens it in your browser. It shows:
- **Operator chat**: one message per decision, with what it sees, its reasoning, its plan, the exact action with its
  target, the result, and the readouts it read. The model's answer streams in token by token while it is thinking.
- **Verifier chat**: each independent check, marked VERIFIED or REJECTED, with quoted on-screen evidence.
- **Live screen**: the latest screenshot with the click, scroll or zoom target drawn on it. Click any thumbnail in
  a chat to pin that frame.
- **Protocol**: step status and actions used per step. Click a step to jump to it in the chat.
- **Logs**: the console log.
- **Supervisor box**: send the operator a note (it arrives before its next decision), Pause/Resume, or Stop.

- **☰ Sessions** (top left, or key `S`): a slide-in panel listing every stored run in `runs/`. 

Options: `--no-browser` (don't open a tab), `--ui-port 9000`, `--no-ui`. To browse stored sessions without
running an agent:

```bash
.venv/bin/python -m tem_agent.live                    # sessions browser over ./runs
.venv/bin/python -m tem_agent.live runs/<timestamp>   # open one run directly
```





