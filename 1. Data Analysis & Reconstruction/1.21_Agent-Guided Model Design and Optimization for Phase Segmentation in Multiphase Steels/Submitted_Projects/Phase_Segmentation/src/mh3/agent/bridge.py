"""A LangChain chat model whose "API" is a folder: every call writes the exact request (system prompt,
messages, tool schemas) to <dir>/req-<n>.json and waits for <dir>/res-<n>.json. Something outside answers:
a person, or a Claude Code subagent acting as the model. The harness around it runs unchanged.

Reply format: {"text": "...", "tool_calls": [{"name": "...", "args": {...}}]}
"""

import json
import os
import time
import uuid

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool


class BridgeChatModel(BaseChatModel):
    bridge_dir: str
    role: str = "?"
    model_name: str = "bridge"
    tools: list = []
    timeout_s: float = 1800

    @property
    def _llm_type(self):
        return "file-bridge"

    def bind_tools(self, tools, **kw):
        schemas = [convert_to_openai_tool(t)["function"] for t in tools]
        return self.model_copy(update={"tools": schemas})

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        os.makedirs(self.bridge_dir, exist_ok=True)
        n = len([f for f in os.listdir(self.bridge_dir) if f.startswith("req-")]) + 1
        req = {"n": n, "role": self.role, "model": self.model_name, "tools": self.tools,
               "messages": [_msg(m) for m in messages]}
        tmp = os.path.join(self.bridge_dir, f"req-{n:03d}.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(req, fh, indent=1)
        os.replace(tmp, os.path.join(self.bridge_dir, f"req-{n:03d}.json"))  # atomic: never read half-written
        res_path = os.path.join(self.bridge_dir, f"res-{n:03d}.json")
        t0 = time.time()
        while not os.path.exists(res_path):
            if time.time() - t0 > self.timeout_s:
                raise TimeoutError(f"no reply to request {n} after {self.timeout_s} s")
            time.sleep(0.5)
        time.sleep(0.2)
        with open(res_path, encoding="utf-8") as fh:
            res = json.load(fh)
        calls = [{"name": c["name"], "args": c.get("args", {}), "id": "b" + uuid.uuid4().hex[:10], "type": "tool_call"}
                 for c in res.get("tool_calls", [])]
        text = res.get("text", "")
        chars_in = sum(len(json.dumps(m)) for m in req["messages"]) + len(json.dumps(self.tools))
        # shortcut: tokens estimated as chars / 4, since no API reports them; fine for a simulation
        usage = {"input_tokens": chars_in // 4, "output_tokens": (len(text) + len(json.dumps(calls))) // 4}
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        if text and run_manager:
            run_manager.on_llm_new_token(text)
        msg = AIMessage(content=text, tool_calls=calls, usage_metadata=usage,
                        response_metadata={"model_name": self.model_name})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _msg(m):
    d = {"type": m.type, "content": m.content if isinstance(m.content, str) else json.dumps(m.content)}
    if getattr(m, "tool_calls", None):
        d["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]
    if m.type == "tool":
        d["tool_name"] = m.name
    return d
