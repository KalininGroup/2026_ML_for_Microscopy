"""The same literature access from the terminal, for the researcher-led track (B1) and for checks.

    python -m mh3.literature search "your query" --why "the decision this is for" --track B1 --try 1
    python -m mh3.literature read openalex:W4392600809 --question "..." [--section "Training"] --track B1 --try 1
    python -m mh3.literature check --passage W4392600809/P12 --quote "..." --supports loss --expect "..." --track B1 --try 1
    python -m mh3.literature log --where "Google Scholar" --query "..." --track B1 --try 1   # a search done by hand
    python -m mh3.literature summary --track B1
    python -m mh3.literature budget                                                        # OpenAlex credits left today

Keys: set OPENALEX_API_KEY, or point MH3_ENV_FILE at a file outside the repo. Calls count per try, as for the agents.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse

from .net import Net, SourceError, keys, load_env_file
from .session import LiteratureSession
from .settings import Settings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mh3.literature", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--track", default="B1")
        p.add_argument("--try", dest="try_n", type=int, default=0, help="try number (calls count per try)")

    p = sub.add_parser("search"); p.add_argument("query"); p.add_argument("--why", required=True); common(p)
    p = sub.add_parser("read"); p.add_argument("paper_id"); p.add_argument("--question", required=True)
    p.add_argument("--section"); common(p)
    p = sub.add_parser("check"); p.add_argument("--passage", required=True); p.add_argument("--quote", required=True)
    p.add_argument("--supports", default=""); p.add_argument("--expect", default="")
    p.add_argument("--metric"); p.add_argument("--direction", choices=["up", "down"]); common(p)
    p = sub.add_parser("log"); p.add_argument("--where", required=True); p.add_argument("--query", required=True)
    p.add_argument("--note", default=""); common(p)
    p = sub.add_parser("summary"); common(p)
    sub.add_parser("budget")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    load_env_file()

    if a.cmd == "budget":
        k = keys().get("OPENALEX_API_KEY")
        if not k:
            print("No OPENALEX_API_KEY set.")
            return 1
        try:
            reply = Net(Settings()).get("https://api.openalex.org/rate-limit?" + urllib.parse.urlencode({"api_key": k}),
                                        use_cache=False)
            rl = json.loads(reply.body).get("rate_limit", {})
            print(f"OpenAlex credits left today: {rl.get('credits_remaining')} of {rl.get('credits_limit')}, "
                  f"resets {rl.get('resets_at')}")
        except SourceError as e:
            print(f"Could not read the budget: {e}")
            return 1
        return 0

    lit = LiteratureSession(a.track)
    lit.start_try(a.try_n)
    lit.calls = sum(1 for r in lit._rows(lit.record_path)   # calls already made in this try, by earlier commands
                    if r.get("try") == a.try_n and r.get("status") in ("ok", "error")
                    and r.get("tool") in ("search_papers", "read_paper"))
    if a.cmd == "search":
        print(lit.search_papers(a.query, a.why)[0])
    elif a.cmd == "read":
        print(lit.read_paper(a.paper_id, a.question, a.section)[0])
    elif a.cmd == "check":
        item = {"passage": a.passage, "quote": a.quote, "supports": a.supports, "expect": a.expect}
        item.update({k: v for k, v in (("metric", a.metric), ("direction", a.direction)) if v})
        res = lit.check_evidence([item])
        print("accepted" if res.ok else "rejected: " + "; ".join(res.problems))
        return 0 if res.ok else 2
    elif a.cmd == "log":
        lit._log({"tool": "manual_search", "status": "ok", "where": a.where, "query": a.query, "note": a.note})
        print("logged")
    elif a.cmd == "summary":
        print(json.dumps(lit.summary(), indent=1))
    print(f"(record: {lit.record_path})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
