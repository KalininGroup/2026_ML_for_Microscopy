"""Literature tool for the agents (T6). Design: docs/literature-tool-design.md.

    from mh3.literature import LiteratureSession, langchain_tools
    lit = LiteratureSession("B2")          # keys come from environment variables
    model = model.bind_tools(langchain_tools(lit))
    lit.start_try(1)                       # before each try: resets the call limit
    result = lit.check_evidence(proposal["evidence"])   # result.ok, result.problems, result.citations
    row["literature"] = lit.try_summary()

By hand (B1): python -m mh3.literature --help   (with src on PYTHONPATH)
"""

from .adapters import anthropic_tools, langchain_tools, run_anthropic_tool_uses
from .net import load_env_file
from .session import TOOLS, EvidenceResult, LiteratureSession
from .settings import Settings

__all__ = ["LiteratureSession", "Settings", "EvidenceResult", "TOOLS", "langchain_tools", "anthropic_tools",
           "run_anthropic_tool_uses", "load_env_file"]
