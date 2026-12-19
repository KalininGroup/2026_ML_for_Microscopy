# first thing to run once the key arrives: one plain call, then a 2-step agent run on the AFM twin
#   $env:ANTHROPIC_API_KEY = "..."   (or ant auth login)
#   uv run python examples/check_key.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import anthropic
from mickit.agent import MODEL, run_agent, afm_tools
from mickit.scope import AFM

client = anthropic.Anthropic()
r = client.messages.create(model=MODEL, max_tokens=2000, output_config={"effort": "low"},
                           messages=[{"role": "user", "content": "Reply with the single word ok."}])
print("model:", r.model, "| stop:", r.stop_reason)
print("reply:", "".join(b.text for b in r.content if b.type == "text"))
print("tokens in/out:", r.usage.input_tokens, r.usage.output_tokens)

afm = AFM()
tools = [t for t in afm_tools(afm) if t["name"] == "trace_retrace"]
msgs, R = run_agent("Call trace_retrace once with I=10, then tell me the mismatch in one sentence.",
                    tools, max_steps=3, effort="low", name="check-key")
called = sum(1 for m in msgs if m["role"] == "user" and isinstance(m["content"], list))
print("tool rounds:", called)
