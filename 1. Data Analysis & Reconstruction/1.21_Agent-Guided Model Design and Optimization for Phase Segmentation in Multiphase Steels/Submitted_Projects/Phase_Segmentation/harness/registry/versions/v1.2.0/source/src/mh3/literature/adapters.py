"""The same two tools for two agent frameworks. The tool logic lives in session.py; these only wrap it.

LangChain (team decision, plan T5/T6):
    tools = langchain_tools(lit); model = model.bind_tools(tools)
Anthropic SDK directly (David's scripts/agent_loop.py uses it today):
    tools = anthropic_tools(); ... results = run_anthropic_tool_uses(lit, response.content)
"""

from __future__ import annotations

from typing import Optional  # module level: string annotations are resolved against module globals

from .session import TOOLS, LiteratureSession


def _call(lit: LiteratureSession, name: str, args: dict) -> tuple[str, dict]:
    if name == "search_papers":
        return lit.search_papers(args.get("query", ""), args.get("why", ""))
    if name == "read_paper":
        return lit.read_paper(args.get("paper_id", ""), args.get("question", ""), args.get("section"))
    return f"Unknown tool: {name}", {"tool": name, "status": "unknown"}


# ------------------------------------------------------------------ LangChain


def langchain_tools(lit: LiteratureSession) -> list:
    """StructuredTools for any LangChain chat model with tool calling. The model gets the text; our code gets
    the record row in ToolMessage.artifact. Tool errors come back as text, the loop never crashes."""

    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field, create_model

    def schema(name: str) -> type[BaseModel]:
        spec = TOOLS[name]
        fields = {}
        for p, (_, desc) in spec["params"].items():
            if p in spec["required"]:
                fields[p] = (str, Field(description=desc))
            else:
                fields[p] = (Optional[str], Field(default=None, description=desc))
        return create_model(f"{name}_args", **fields)

    def search_papers(query: str, why: str) -> tuple[str, dict]:
        return lit.search_papers(query, why)

    def read_paper(paper_id: str, question: str, section: Optional[str] = None) -> tuple[str, dict]:
        return lit.read_paper(paper_id, question, section)

    return [StructuredTool.from_function(fn, name=name, description=TOOLS[name]["description"],
                                         args_schema=schema(name), response_format="content_and_artifact",
                                         handle_tool_error=True)
            for name, fn in (("search_papers", search_papers), ("read_paper", read_paper))]


# ------------------------------------------------------------------ Anthropic SDK


def anthropic_tools() -> list[dict]:
    """Tool definitions for anthropic.Anthropic().messages.create(tools=...)."""
    out = []
    for name, spec in TOOLS.items():
        props = {p: {"type": t, "description": d} for p, (t, d) in spec["params"].items()}
        out.append({"name": name, "description": spec["description"],
                    "input_schema": {"type": "object", "properties": props, "required": spec["required"]}})
    return out


def run_anthropic_tool_uses(lit: LiteratureSession, content_blocks) -> list[dict]:
    """Run every tool_use block of a reply; returns the tool_result blocks for the next user message.
    Only literature tools are handled here; other tool_use blocks are left to the caller."""
    results = []
    for block in content_blocks:
        btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
        name = getattr(block, "name", None) or (block.get("name") if isinstance(block, dict) else None)
        if btype != "tool_use" or name not in TOOLS:
            continue
        args = getattr(block, "input", None) or (block.get("input") if isinstance(block, dict) else {}) or {}
        bid = getattr(block, "id", None) or block.get("id")
        try:
            text, _ = _call(lit, name, args)
            results.append({"type": "tool_result", "tool_use_id": bid, "content": text})
        except Exception as e:  # never crash the loop
            results.append({"type": "tool_result", "tool_use_id": bid, "content": f"{name} failed: {e}", "is_error": True})
    return results
