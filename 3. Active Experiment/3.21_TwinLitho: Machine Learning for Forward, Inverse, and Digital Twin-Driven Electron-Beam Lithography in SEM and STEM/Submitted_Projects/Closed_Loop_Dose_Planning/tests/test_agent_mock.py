"""Exercise ClaudeAgent against the real anthropic SDK with a mocked HTTP transport (no key, no network)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, anthropic, torch
try:
    import httpx2 as httpx   # newer anthropic SDKs
except ImportError:
    import httpx
from agent_loop import *
script = iter([
  [{"type":"text","text":"Measuring the current exposure first."},{"type":"tool_use","id":"toolu_1","name":"measure_current_exposure","input":{}}],
  [{"type":"text","text":"Drift: pattern displaced; updating belief."},{"type":"tool_use","id":"toolu_2","name":"update_twin_belief","input":{"dx":4,"dy":-1}},
   {"type":"tool_use","id":"toolu_3","name":"replan","input":{"steps":20}}],
  [{"type":"tool_use","id":"toolu_4","name":"measure_current_exposure","input":{}}],
  [{"type":"text","text":"Done."},{"type":"tool_use","id":"toolu_5","name":"finish","input":{"diagnosis":"drift mostly"}}],
])
seen = []
def handler(req):
    body = json.loads(req.content); seen.append(body)
    content = next(script)
    stop = 'tool_use' if any(b['type']=='tool_use' for b in content) else 'end_turn'
    return httpx.Response(200, json={"id":"msg_1","type":"message","role":"assistant","model":body["model"],"content":content,
            "stop_reason":stop,"stop_sequence":None,"usage":{"input_tokens":100,"output_tokens":20}})
client = anthropic.Anthropic(api_key='sk-test', http_client=httpx.Client(transport=httpx.MockTransport(handler)))
net = UNet(); net.load_state_dict(torch.load('weights/unet_nominal.pt')); net.eval()
ep = Episode('dots', 101, PUBLIC_SHIFT, net, 6)
agent = ClaudeAgent('claude-sonnet-5-5', client=client)
out = []; diag = agent.run(ep, lambda s: out.append(s))
print('\n'.join(out)); print('diagnosis:', diag, '| usage', agent.usage, '| requests', len(seen))
last = seen[-1]['messages']
print('roles:', [m['role'] for m in last]); print('last tool_result msg:', json.dumps(last[-1])[:200])
assert seen[0]['tools'][0]['name']=='measure_current_exposure' and seen[0]['model']=='claude-sonnet-5-5'
assert ep.n_exposures == 2 and diag == 'drift mostly'
print('MOCK OK')
